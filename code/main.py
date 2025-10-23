'''
Master Thesis - DNN Model

Author: Enzo Durel
'''
# Standard libraries
import tensorflow as tf
import wandb
import socket
import keras

import pickle
import argparse
import os
import sys

# Keras3 way of doing things
from keras.utils import plot_model

# Location for libraries (you will likely just use './')
tf_tools = "distribute/"
sys.path.append(tf_tools)

# Import project modules
from parser import *
from tools import *
from model import *
from plot_fig import *
from symbiotic_metrics import *
from job_control import *

#################################################################
#                         Experience                            #
#################################################################

def execute_exp(args:argparse.ArgumentParser=None):
    '''
    Perform the training and evaluation for a single model
    
    @args Argparse arguments
    '''
    # Modify the args if an exp_index is specified
    params_str = augment_args(args)
    print("Params:", params_str)
    
    # Compute output file name base
    fbase = generate_fname(args, params_str)
    print("File name base:", fbase)

    # Output pickle file name
    fname_out = "%s_results.pkl"%(fbase)

    # Is this a test run?
    if(args.nogo):
        # Don't execute the experiment
        print("Test run only")
        return None
    
    # Start wandb
    if not args.nowandb:
        predict_dim_str = "" if args.predict_dim is None else "_%d"%args.predict_dim
        exp_index_str = "" if args.exp_index is None else "_IN_%03d"%args.exp_index
        run = wandb.init(project=args.project,
                         name='%s_%s_%s%s_NT%s_R%d'%(
                             args.exp_type,
                             args.label,
                             args.output_type,
                             predict_dim_str,
                             exp_index_str,
                             args.rotation),
                         notes=fbase,
                         config=vars(args))
        # Log hostname
        wandb.log({'hostname': socket.gethostname()})

    #####################################
    #          Load Dataset             #
    #####################################
    
    # swf = read_swf_dataset(args.dataset)

    swf = read_swf_dataset_with_features(args.dataset,
                                         tz="UTC",
                                         drop_unknown_all=True,
                                         keep_original_cols=False)

    assert swf is not None, "Unable to load data"

    train, valid, test = split_swf_dataset(swf)

    # main.py (after split_swf_dataset)
    artifact = build_and_save_preproc(train,
                                      save_path="preprocs.pkl",
                                      use_calendar_embeddings=False,
                                      include_optional_ids=True)

    Xnum_tr, Xnum_va, Xnum_te, \
        Xcats_tr, Xcats_va, Xcats_te, \
        y_tr, y_va, y_te, cardinalities = compute_embeddings(train, valid, test,
                                                             use_calendar_embeddings=False,
                                                             include_optional_ids=True)

    batch_size = 1024
    ds_tr = make_ds(Xnum_tr, Xcats_tr, batch_size, y_tr, shuffle=True)
    ds_va = make_ds(Xnum_va, Xcats_va, batch_size, y_va, shuffle=False)
    ds_te = make_ds(Xnum_te, Xcats_te, batch_size, y_te, shuffle=False)

    #####################################
    #           Model Build             #
    #####################################
    # Metrics
    metrics = []

    model = dnn_qlogits_with_embeddings(
        num_numeric=Xnum_tr.shape[1],
        cardinalities=cardinalities,
        hidden=tuple(args.hidden),
        n_output=3,
        activation=args.activation_hidden,
        dropout=args.dropout,
        kernel_regularizer=args.L2_regularization,
        kernel_regularizer_L1 = args.L1_regularization,
        lrate=args.lrate,
        activation_out=args.activation_out,
        metrics=metrics)

    #model = dnn_qmonotone_with_embeddings(
    #    num_numeric=Xnum_tr.shape[1],
    #    cardinalities=cardinalities)

    # model = deep_network_basic(ins_training.shape[1], tuple(args.hidden), outs_training.shape[1],     
    #                            activation=args.activation_hidden,
    #                            dropout = args.dropout,
    #                            dropout_input = args.dropout,
    #                            kernel_regularizer = args.L2_regularization,
    #                            kernel_regularizer_L1 = args.L1_regularization,
    #                            lrate=args.lrate,
    #                            activation_out=args.activation_out,
    #                            metrics=[fvaf, rmse])
    
    # Report if verbosity is turned on
    if args.verbose >= 1:
        print(model.summary())

    if args.render:
        fname = '%s_model_plot.png'%fbase
        plot_model(model, to_file=fname, show_shapes=True, show_layer_names=True)
        if not args.nowandb:
            wandb.log({'model architecture': wandb.Image(fname)})
    
    # Callbacks
    cbs = []
    if args.early_stopping:
        cbs.append(keras.callbacks.EarlyStopping(monitor="val_loss",
                                                 patience=args.patience,
                                                 restore_best_weights=True,
                                                 min_delta=args.min_delta))

    if not args.nowandb:
        cbs.append(wandb.keras.WandbMetricsLogger())
        eval_cb = EvalAndLogQuantiles(
            ds_te=ds_te,
            train_df=train,
            test_df=test,
            name_prefix="test",
            calibrate_on_val=True,
            ds_va=ds_va,
            y_log_val=y_va,                
            shifts=(False, False, False)
        )
        cbs.append(eval_cb)
    
    #####################################
    #          Model Fitting            #
    #####################################
        
    # history = model.fit(x=ins_training,
    #                     y=outs_training,
    #                     epochs=args.epochs,
    #                     verbose=args.verbose>=2,
    #                     validation_data=(ins_validation, outs_validation), 
    #                     callbacks=cbs)

    print("Fitting model...")
    
    history = model.fit(ds_tr,
                        validation_data=ds_va,
                        epochs=args.epochs,
                        callbacks=cbs,
                        verbose=args.verbose>=2)

    #####################################
    #             Model log             #
    #####################################

    print("Rendering results...")

    results = {} # Log data
    results['args'] = args
    
    # results['folds'] = folds
    results['history'] = history.history

    #####################################
    #          Model evaluation         #
    #####################################
    
    results = {}
    results['args'] = args
    results['history'] = history.history

    # Pull from the eval callback (last item in cbs here)
    if not args.nowandb:
        eval_cb = [cb for cb in cbs if isinstance(cb, EvalAndLogQuantiles)][0]
        results['test_metrics'] = eval_cb.metrics_
        results['test_arrays']  = eval_cb.arrays_

    #####################################
    #               Save                #
    #####################################
        
    # Save pickle
    with open(fname_out, "wb") as fp:
        print("Pickle dump...")
        pickle.dump(results, fp)

    if (args.save):
        print("Saving the model...")
        model.save('models/model.keras')
        
    # (Optional) log the pickle to W&B so it’s versioned with the run
    if not args.nowandb:
        print("Closing WandB...")
        art = wandb.Artifact(f"{args.label}-results", type="results")
        art.add_file(fname_out)
        wandb.log_artifact(art)
        wandb.finish()

    print("Experiment done.")

    return model

#################################################################
#                          Main                                 #
#################################################################

if __name__ == "__main__":
    print("Enter to python code")
    
    parser = create_parser()
    args = parser.parse_args()
    check_args(args)

    # Turn off GPUs?
    if not args.gpu or "CUDA_VISIBLE_DEVICES" not in os.environ.keys():
        tf.config.set_visible_devices([], 'GPU')
        print('NO VISIBLE DEVICES!!!!')


    # GPU check
    visible_devices = tf.config.get_visible_devices('GPU')
    n_visible_devices = len(visible_devices)

    print('GPUS:', visible_devices)
    if(n_visible_devices > 0):
        for device in visible_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print('We have %d GPUs\n'%n_visible_devices)
    else:
        print('NO GPU')

    # Set number of threads, if it is specified
    if args.cpus_per_task is not None:
        tf.config.threading.set_intra_op_parallelism_threads(args.cpus_per_task//2)
        tf.config.threading.set_inter_op_parallelism_threads(args.cpus_per_task//2)

    # Which job to do?
    if(args.check):
        # Just look at which results files have NOT been created yet
        check_completeness(args)
    else:
        # Do the work
        execute_exp(args)
