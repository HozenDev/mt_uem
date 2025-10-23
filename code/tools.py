'''
Usefuls methods used in different programs

Author: Enzo Durel (enzo.durel@gmail.com)
'''

import pandas as pd
import tensorflow as tf
import keras
import wandb
import numpy as np
import pickle

from sklearn.metrics import mean_squared_log_error

#####################################
#        Evaluation Tools           #
#####################################

def pinball_np(y, yhat, q):
    e = y - yhat
    return np.mean(np.maximum(q*e, (q-1)*e))

def enforce_monotonic(Q):  # Q: [N,3] -> sort columns P50<=P80<=P95
    Qs = np.sort(Q, axis=1)
    return Qs

def eval_quantiles(train_df, test_df, Qlog_test):
    """
    train_df/test_df must contain 'run_time' (seconds). Qlog_test is model
    outputs on test in log space with columns [P50,P80,P95].
    Returns a dict of scalar metrics, plus arrays.
    """
    y_true = test_df["run_time"].to_numpy()
    Qsec   = np.expm1(Qlog_test)           # back to seconds
    Qsec   = enforce_monotonic(Qsec)
    p50, p80, p95 = Qsec.T

    # Pinball loss (test)
    ql50 = pinball_np(y_true, p50, 0.5)
    ql80 = pinball_np(y_true, p80, 0.8)
    ql95 = pinball_np(y_true, p95, 0.95)

    # Constant baselines from TRAIN window
    q50g = np.quantile(train_df["run_time"], 0.50)
    q80g = np.quantile(train_df["run_time"], 0.80)
    q95g = np.quantile(train_df["run_time"], 0.95)
    ql50c = pinball_np(y_true, np.full_like(y_true, q50g), 0.5)
    ql80c = pinball_np(y_true, np.full_like(y_true, q80g), 0.8)
    ql95c = pinball_np(y_true, np.full_like(y_true, q95g), 0.95)

    # Coverage / safety
    cov50 = (y_true <= p50).mean()
    cov80 = (y_true <= p80).mean()
    cov95 = (y_true <= p95).mean()
    under95 = 1.0 - cov95

    # Scale-aware accuracy
    rmsle_p50 = mean_squared_log_error(y_true, np.clip(p50, 1, None))**0.5

    metrics = dict(
        ql50=ql50, ql80=ql80, ql95=ql95,
        normQL50=ql50/ql50c, normQL80=ql80/ql80c, normQL95=ql95/ql95c,
        cov50=cov50, cov80=cov80, cov95=cov95, under95=under95,
        rmsle_p50=rmsle_p50,
        p95_median_gap=float(np.median(p95 - p50)),
        p95_rel_median_gap=float(np.median((p95 - p50) / np.maximum(p50, 1)))
    )
    arrays = dict(y_true=y_true, p50=p50, p80=p80, p95=p95)
    return metrics, arrays

class EvalAndLogQuantiles(keras.callbacks.Callback):
    def __init__(self, ds_te, train_df, test_df, name_prefix="test",
                 calibrate_on_val=False, ds_va=None, y_log_val=None, shifts=(False, False, False)):
        """
        - ds_te: tf.data for TEST (features, labels ignored)
        - train_df/test_df: pandas with 'run_time' (seconds)
        - calibrate_on_val=True to compute log-space median shifts on VAL
        - ds_va: tf.data for VALIDATION (features, labels ignored)
        - y_log_val: validation labels in LOG space (if your y_va is already log1p, pass that)
        - shifts: whether to also shifts with biaises
        - eval_fn: your eval_quantiles function; if None, I'll import from globals
        """
        super().__init__()
        self.ds_te = ds_te
        self.train_df = train_df
        self.test_df = test_df
        self.name_prefix = name_prefix
        self.calibrate_on_val = calibrate_on_val
        self.ds_va = ds_va
        self.y_log_val = y_log_val
        self.shift_p50 = shifts[0]
        self.shift_p80 = shifts[1]
        self.shift_p95 = shifts[2]
        self.eval_fn = eval_quantiles

    def on_train_end(self, logs=None):
        # 1) Optional calibration on VALIDATION in LOG space
        b50 = b80 = b95 = 0.0
        if self.calibrate_on_val:
            assert self.ds_va is not None and self.y_log_val is not None, \
                "Provide ds_va and y_log_val for calibration"
            Qlog_val = self.model.predict(self.ds_va, verbose=0)  # [Nval, 3]
            ylv = self.y_log_val.reshape(-1)
            b50 = float(np.median(ylv - Qlog_val[:, 0])) if self.shift_p50 else 0.0
            b80 = float(np.median(ylv - Qlog_val[:, 1])) if self.shift_p80 else 0.0
            b95 = float(np.median(ylv - Qlog_val[:, 2])) if self.shift_p95 else 0.0

        # 2) Predict TEST in LOG space and apply shifts
        Qlog_te = self.model.predict(self.ds_te, verbose=0)      # [Ntest, 3]
        Qlog_te[:, 0] += b50 
        Qlog_te[:, 1] += b80
        Qlog_te[:, 2] += b95

        # 3) Evaluate (uses your existing eval_quantiles)
        metrics, arrays = self.eval_fn(self.train_df, self.test_df, Qlog_te)

        # Attach calibration info
        metrics.update({"cal_b50": b50, "cal_b80": b80, "cal_b95": b95})

        # Save on the callback
        self.metrics_ = metrics
        self.arrays_  = arrays

        # Log to W&B if available
        if wandb.run is not None:
            wandb.log({f"{self.name_prefix}/" + k: v for k, v in metrics.items()})

#####################################
#            DNN Tools              #
#####################################

def compute_embeddings(train, valid, test,
                       use_calendar_embeddings=True,
                       include_optional_ids=True):
    """
    Build inputs for a tabular DNN with embeddings + numerics using leakage-safe features.

    Categorical (embedded):
      - uid (always)
      - app_id, queue_id, partition_id, group_id (if present & include_optional_ids)
      - submit_hour, submit_weekday, submit_month, week_of_year (if use_calendar_embeddings)

    Numeric:
      - log1p(proc_req), log1p(user_est), log1p(think_time)
      - proc_alloc (ONLY if it meaningfully differs from proc_req in TRAIN)
      - (no wait_time; it's not known at submit time)

    Returns (same order as your old function):
      Xnum_tr, Xnum_va, Xnum_te,
      Xcats_tr, Xcats_va, Xcats_te,
      y_tr, y_va, y_te,
      cardinalities
    """
    # ---------- target (log seconds) ----------
    for d in (train, valid, test):
        d["y_log"] = np.log1p(d["run_time"].clip(lower=0))

    # ---------- choose categorical columns ----------
    cat_cols = []

    # high-cardinality IDs
    if "uid" in train.columns: cat_cols.append("uid")
    if include_optional_ids and "app_id" in train.columns and train["app_id"].notna().any():
        cat_cols.append("app_id")
    if include_optional_ids and "queue_id" in train.columns and train["queue_id"].notna().any():
        cat_cols.append("queue_id")
    if include_optional_ids and "partition_id" in train.columns and train["partition_id"].notna().any():
        cat_cols.append("partition_id")
    if include_optional_ids and "group_id" in train.columns and train["group_id"].notna().any():
        cat_cols.append("group_id")

    # calendar buckets as embeddings (recommended; dims will be tiny)
    if use_calendar_embeddings:
        for c in ["submit_hour", "submit_weekday", "submit_month", "week_of_year"]:
            if c in train.columns:
                cat_cols.append(c)

    # ---------- map categoricals -> integer codes (fit on TRAIN only) ----------
    cat_maps = {}
    for c in cat_cols:
        # train-only vocab; reserve 0 for <unk>
        cats = train[c].astype("Int64").astype("category").cat.categories.tolist()
        cat_maps[c] = {v: i + 1 for i, v in enumerate(cats)}  # +1 to keep 0 for unseen

        def _map(dfcol, m=cat_maps[c]):
            return dfcol.map(m).fillna(0).astype("int32")

        train[c + "_code"] = _map(train[c])
        valid[c + "_code"] = _map(valid[c])
        test[c + "_code"]  = _map(test[c])

    # ---------- choose numeric columns ----------
    # base numerics available at submit time
    base_num = []
    if "proc_req" in train.columns:   base_num.append("proc_req")
    if "user_est" in train.columns:   base_num.append("user_est")
    if "think_time" in train.columns: base_num.append("think_time")

    # include proc_alloc ONLY if it differs from proc_req in TRAIN (i.e., carries info)
    if "proc_alloc" in train.columns and "proc_req" in train.columns:
        differs = (train["proc_alloc"].fillna(-1) != train["proc_req"].fillna(-1)).any()
        if differs:
            base_num.append("proc_alloc")

    # transform heavy-tailed numerics with log1p (keep alloc as-is if included)
    log1p_cols = [c for c in ["proc_req", "user_est", "think_time"] if c in base_num]
    linear_cols = [c for c in base_num if c not in log1p_cols]

    def _build_numeric(df, med_fit=None, mu_fit=None, sd_fit=None):
        Xparts = []

        if log1p_cols:
            Xlog = np.log1p(df[log1p_cols].clip(lower=0)).astype("float32")
            Xparts.append(Xlog)

        if linear_cols:
            Xlin = df[linear_cols].astype("float32")
            Xparts.append(Xlin)

        X = pd.concat(Xparts, axis=1) if len(Xparts) > 1 else (Xparts[0] if Xparts else pd.DataFrame(index=df.index))

        # impute with TRAIN medians, then standardize with TRAIN stats
        if med_fit is None:
            med = X.median(numeric_only=True)
            mu  = X.fillna(med).mean(numeric_only=True)
            sd  = X.fillna(med).std(numeric_only=True).replace(0, 1.0)
            Xn  = (X.fillna(med) - mu) / sd
            return Xn.astype("float32"), med, mu, sd
        else:
            Xn = (X.fillna(med_fit) - mu_fit) / sd_fit
            return Xn.astype("float32")

    # fit stats on TRAIN
    Xnum_tr, med, mu, sd = _build_numeric(train)
    # apply to VALID/TEST
    Xnum_va = _build_numeric(valid, med, mu, sd)
    Xnum_te = _build_numeric(test,  med, mu, sd)

    # ---------- pack categorical matrices ----------
    if cat_cols:
        Xcats_tr = train[[c + "_code" for c in cat_cols]].to_numpy(dtype="int32")
        Xcats_va = valid[[c + "_code" for c in cat_cols]].to_numpy(dtype="int32")
        Xcats_te = test [[c + "_code" for c in cat_cols]].to_numpy(dtype="int32")
        cardinalities = [int(train[c].nunique()) + 1 for c in cat_cols]  # +1 for <unk>
    else:
        # no categoricals present
        Xcats_tr = np.zeros((len(train), 0), dtype="int32")
        Xcats_va = np.zeros((len(valid), 0), dtype="int32")
        Xcats_te = np.zeros((len(test),  0), dtype="int32")
        cardinalities = []

    # ---------- targets ----------
    y_tr = train["y_log"].to_numpy(dtype="float32")
    y_va = valid["y_log"].to_numpy(dtype="float32")
    y_te = test ["y_log"].to_numpy(dtype="float32")

    return Xnum_tr, Xnum_va, Xnum_te, Xcats_tr, Xcats_va, Xcats_te, y_tr, y_va, y_te, cardinalities

#####################################
#          Dataset Tools            #
#####################################

def make_ds(Xnum, Xcats, batch_size, y=None, shuffle=False):
    # Build dict inputs (one numeric + 4 categorical)
    ds_inputs = {
        "num": Xnum.to_numpy(),
        **{f"cat_{i}": Xcats[:, i] for i in range(Xcats.shape[1])}
    }
    if y is None:
        ds = tf.data.Dataset.from_tensor_slices(ds_inputs)
    else:
        ds = tf.data.Dataset.from_tensor_slices((ds_inputs, y))
    if shuffle:
        ds = ds.shuffle(262144, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def read_swf_dataset(path):
    COLS = [
        "job_id","submit_time","wait_time","run_time","alloc_procs","avg_cpu",
        "used_mem_kb","req_procs","req_time","req_mem_kb","status",
        "user_id","group_id","app_id","queue_id","partition_id",
        "preceding_job","think_time"
    ]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        engine="python",
        comment=";",           # ignore SWF comments/header lines
        names=COLS,
        na_values=[-1, "-1"],
        usecols=range(18)
    )

    # Keep completed jobs only for simple regression (no censoring).
    # If you want to model kills/timeouts, switch to a survival objective.
    df = df[(df["status"] == 1) & (df["run_time"] > 0) & (df["alloc_procs"] > 0)].copy()

    always_missing = [c for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=always_missing)

    return df

def read_swf_dataset_with_features(path, tz="UTC", drop_unknown_all=True, keep_original_cols=True):
    """
    Load an SWF file and add the 11 engineered features used in the paper.

    Added columns (all safe at submit time):
      - proc_alloc       : allocated cores (falls back to req_procs if alloc_procs missing)
      - proc_req         : requested cores
      - user_est         : user runtime estimate (from SWF 'req_time')
      - uid              : user id (copied from SWF 'user_id')
      - submit_hour      : hour of day (0..23) from submit_time
      - submit_weekday   : weekday (0=Mon..6=Sun)
      - submit_day       : day of month (1..31)
      - submit_month     : month (1..12)
      - submit_year      : calendar year (e.g., 2025)
      - think_time       : seconds since this user's previous submission (non-negative)
      - week_of_year     : ISO week number (1..53)

    Notes:
      * SWF unknowns (-1) are treated as NaN on load.
      * Keeps only completed jobs with positive runtime and cores.
      * If alloc_procs differs from req_procs and is reliably known at submit in your system, keep it.
        Otherwise we still expose 'proc_alloc' but it equals req_procs when alloc_procs is missing.
      * If your SWF header defines 'req_time' as CPU-time-per-proc (rare), replace user_est logic accordingly.

    Returns:
      pandas.DataFrame with original columns (optional) + engineered features.
      You can get exactly the 11 fields via: df[FEATURE_COLS]
    """
    COLS = [
        "job_id","submit_time","wait_time","run_time","alloc_procs","avg_cpu",
        "used_mem_kb","req_procs","req_time","req_mem_kb","status",
        "user_id","group_id","app_id","queue_id","partition_id",
        "preceding_job","think_time"  # SWF's optional think_time; we'll recompute our own below
    ]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        engine="python",
        comment=";",
        names=COLS,
        na_values=[-1, "-1"],
        usecols=range(18)
    )

    # Keep completed jobs with positive runtime and nonzero cores
    df = df[(df["status"] == 1) & (df["run_time"] > 0)].copy()
    if "alloc_procs" in df.columns:
        df = df[(df["alloc_procs"].fillna(0) > 0) | (df["req_procs"].fillna(0) > 0)]

    # Optionally drop columns that are 100% missing (saves memory)
    if drop_unknown_all:
        always_missing = [c for c in df.columns if df[c].isna().all()]
        # We'll keep 'req_time' even if missing now, because it's part of engineered features.
        always_missing = [c for c in always_missing if c not in {"req_time"}]
        df = df.drop(columns=always_missing)

    # === Derive calendar/time features from submit_time (assumed seconds) ===
    # Use UTC by default; change tz if your timestamps are local.
    ts = pd.to_datetime(df["submit_time"], unit="s", utc=True).dt.tz_convert(tz) if tz else pd.to_datetime(df["submit_time"], unit="s", utc=True)

    df["submit_hour"]    = ts.dt.hour.astype("Int16")
    df["submit_weekday"] = ts.dt.dayofweek.astype("Int8")          # 0=Mon..6=Sun
    df["submit_day"]     = ts.dt.day.astype("Int8")                # 1..31
    df["submit_month"]   = ts.dt.month.astype("Int8")              # 1..12
    df["submit_year"]    = ts.dt.year.astype("Int16")
    # ISO week-of-year (1..53)
    # pandas 2.0+: .dt.isocalendar() returns a DataFrame with week as UInt32 → cast down
    df["week_of_year"]   = ts.dt.isocalendar().week.astype("Int16")

    # === Think time (per-user interarrival, no leakage) ===
    # Sort by (user_id, submit_time), difference with previous submission for the SAME user.
    if "user_id" not in df.columns:
        # if missing, create a dummy uid to still define think_time deterministically
        df["user_id"] = 0
    df = df.sort_values(["user_id", "submit_time"], kind="mergesort").reset_index(drop=True)
    prev_submit = df.groupby("user_id", sort=False)["submit_time"].shift(1)
    think = (df["submit_time"] - prev_submit).fillna(0)
    df["think_time"] = think.clip(lower=0).astype("Int64")  # overwrite with engineered version

    # === Map engineered feature names ===
    # proc_alloc: prefer alloc_procs if present; else fall back to req_procs
    df["proc_req"]   = df["req_procs"].astype("Int64", errors="ignore")
    df["proc_alloc"] = df["alloc_procs"].fillna(df["req_procs"]).astype("Int64", errors="ignore")
    df["user_est"]   = df["req_time"].astype("Int64", errors="ignore")  # assumes SWF req_time is wallclock request
    df["uid"]        = df["user_id"].astype("Int64", errors="ignore")

    # Keep exactly the 11 designed fields in a constant for convenience
    FEATURE_COLS = [
        "proc_alloc", "proc_req", "user_est", "uid",
        "submit_hour", "submit_weekday", "submit_day",
        "submit_month", "submit_year", "think_time", "week_of_year"
    ]
    df.attrs["feature_cols"] = FEATURE_COLS  # stash for later use

    if not keep_original_cols:
        # Return only the engineered features + target columns typically needed downstream
        keep = FEATURE_COLS + [c for c in ["run_time", "submit_time", "queue_id", "partition_id", "req_procs"] if c in df.columns]
        return df[keep].copy()

    return df

def split_swf_dataset(df):
    df = df.sort_values("submit_time").reset_index(drop=True)
    t1 = df["submit_time"].quantile(0.70)  # ~70% train
    t2 = df["submit_time"].quantile(0.85)  # ~15% valid, 15% test

    train = df[df["submit_time"] <= t1].copy()
    valid = df[(df["submit_time"] > t1) & (df["submit_time"] <= t2)].copy()
    test  = df[df["submit_time"] > t2].copy()

    return train, valid, test


def generate_fname(args, params_str):
    '''
    Generate the base file name for output files/directories.
    
    The approach is to encode the key experimental parameters in the file name.  This
    way, they are unique and easy to identify after the fact.
    
    Expand this as needed
    '''
    # Hidden unit configuration
    hidden_str = '_'.join(str(x) for x in args.hidden)
    
    # Dimension being predicted
    if args.predict_dim is None:
        predict_str = args.output_type
    else:
        predict_str = '%s_%d'%(args.output_type, args.predict_dim)

    if args.L1_regularization is not None:
        Lx_str = '_L1_%f'%args.L1_regularization
        
    elif args.L2_regularization is not None:
        Lx_str = '_L2_%f'%args.L2_regularization
    else:
        Lx_str = ''
        
    # Put it all together, including #of training folds and the experiment rotation
    return "%s/%s_%s_%s%s_hidden_%s_%s"%(args.results_path, args.exp_type, args.label,
                                       predict_str, Lx_str, hidden_str, params_str)

def build_and_save_preproc(train: pd.DataFrame,
                           save_path: str = "preprocs.pkl",
                           use_calendar_embeddings: bool = True,
                           include_optional_ids: bool = True):
    """
    Build preprocessing artifacts from the TRAIN split and save them to disk.

    What gets saved (dict):
      - cat_cols: categorical columns used for embeddings (order matters)
      - num_cols: numeric feature columns after selection (order matters)
      - cat_maps: dict[col] -> {raw_value: int_code}, with 0 reserved for <unk>
      - med, mu, sd: pandas.Series of impute medians, means, stds for standardized numerics
      - use_calendar_embeddings: flag so serving code knows how calendars were handled

    It matches the choices made inside compute_embeddings(), so serving will be consistent.
    """

    # ---------- choose categorical columns (same as compute_embeddings) ----------
    cat_cols = []

    # high-cardinality IDs
    if "uid" in train.columns: cat_cols.append("uid")
    if include_optional_ids and "app_id" in train.columns and train["app_id"].notna().any():
        cat_cols.append("app_id")
    if include_optional_ids and "queue_id" in train.columns and train["queue_id"].notna().any():
        cat_cols.append("queue_id")
    if include_optional_ids and "partition_id" in train.columns and train["partition_id"].notna().any():
        cat_cols.append("partition_id")
    if include_optional_ids and "group_id" in train.columns and train["group_id"].notna().any():
        cat_cols.append("group_id")

    # calendar buckets as embeddings
    if use_calendar_embeddings:
        for c in ["submit_hour", "submit_weekday", "submit_month", "week_of_year"]:
            if c in train.columns:
                cat_cols.append(c)

    # ---------- build categorical maps on TRAIN only ----------
    cat_maps = {}
    for c in cat_cols:
        cats = train[c].astype("Int64").astype("category").cat.categories.tolist()
        cat_maps[c] = {v: i + 1 for i, v in enumerate(cats)}  # reserve 0 for <unk>

    # ---------- choose numeric columns (same as compute_embeddings) ----------
    base_num = []
    if "proc_req" in train.columns:   base_num.append("proc_req")
    if "user_est" in train.columns:   base_num.append("user_est")
    if "think_time" in train.columns: base_num.append("think_time")

    # include proc_alloc only if it carries extra info vs proc_req
    if "proc_alloc" in train.columns and "proc_req" in train.columns:
        differs = (train["proc_alloc"].fillna(-1) != train["proc_req"].fillna(-1)).any()
        if differs:
            base_num.append("proc_alloc")

    # transform heavy-tailed numerics with log1p
    log1p_cols = [c for c in ["proc_req", "user_est", "think_time"] if c in base_num]
    linear_cols = [c for c in base_num if c not in log1p_cols]
    num_cols = log1p_cols + linear_cols  # final order used downstream

    # ---------- compute train medians/means/std on transformed numerics ----------
    parts = []
    if log1p_cols:
        Xlog = np.log1p(train[log1p_cols].clip(lower=0)).astype("float32")
        parts.append(Xlog)
    if linear_cols:
        Xlin = train[linear_cols].astype("float32")
        parts.append(Xlin)

    if parts:
        Xtrain = pd.concat(parts, axis=1)
        med = Xtrain.median(numeric_only=True)
        mu  = Xtrain.fillna(med).mean(numeric_only=True)
        sd  = Xtrain.fillna(med).std(numeric_only=True).replace(0, 1.0)
    else:
        # Edge case: no numeric features
        med = pd.Series(dtype="float32")
        mu  = pd.Series(dtype="float32")
        sd  = pd.Series(dtype="float32")

    artifact = {
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_maps": cat_maps,
        "med": med,
        "mu":  mu,
        "sd":  sd,
        "use_calendar_embeddings": bool(use_calendar_embeddings),
    }

    with open(save_path, "wb") as f:
        pickle.dump(artifact, f)

    return artifact
