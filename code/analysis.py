import pickle
import numpy as np

fname_out = "results/exp/dropout_DNN_RAW_NET_theta_1_hidden_200_100_50_25_12_6_JI_dropout_0.015625_results.pkl"

with open(fname_out, "rb") as fp:
    res = pickle.load(fp)

m = res["test_metrics"]
arr = res["test_arrays"]

n = len(arr["y_true"])
under = np.mean(arr["y_true"] > arr["p95"])
se = (under * (1-under) / n) ** 0.5

print(f"under95={under:.3f}  95% CI ≈ [{max(0, under-1.96*se):.3f}, {min(1, under+1.96*se):.3f}]")
print(np.median(arr["p50"] / np.clip(arr["y_true"], 1, None)))

rat = arr["p50"] / np.maximum(arr["y_true"], 1)
print("ratio percentiles:", np.percentile(rat, [50, 75, 90, 95, 99, 99.9]))



