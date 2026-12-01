#!/usr/bin/env python
# coding: utf-8


import json
import pandas as pd
import numpy as np
import cupy as cp
import random

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, recall_score, confusion_matrix, roc_auc_score, matthews_corrcoef

from hyperopt import hp # for hyperparameters tuning
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe, space_eval 
from hyperopt.early_stop import no_progress_loss

import shap

import matplotlib.pyplot as plt

import json

from multiprocessing import Pool, cpu_count
import subprocess

from collections import Counter
from collections import defaultdict


from datetime import datetime
import time
import argparse

# --------------------------------
# - This read the config file that contain the input_file in genotype matrix file
# and all parameters that need to be set (see below) 
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()


# --------------------------------
# --- Load the input variables
with open(args.config) as f:
    config = json.load(f)
# - path to genotype matrix and rsid_mapping
# The genotype matrix only contain the rsid, the rsid_mapping assigned this rsid
# to the chr and position of the variant. Useful when mapped on dbSNP
genotype_path     = config["genotype_path"]
rsid_mapping_path = config["rsid_mapping_path"]

# - path to write the output
param_out = config["param_out"]
train_build_size = config.get("train_build_size", 0.5)
test_size = config.get("test_size", 0.1)

nb_snps_folds    = config.get("nb_snps_folds", 5)

rd_state_test  = config.get("rd_state_test", 42)
rd_state_build  = config.get("rd_state_build", 42)
give_shuffle_snps = config.get("give_shuffle_snps", [])

n_jobs    = config["n_jobs"]
device    = config.get("device", "cuda:0")
set_max_bin = config.get("set_max_bin", "no")
iteration_evals = config["iteration_evals"]
repeat_id = config["repeat_id"]

log_file  = config.get("log_file_s1", "ouput_log_s1.txt")
disease_name=config.get("disease_name", "diseaseX")

# --------------------------------


# --------------------------------
# - For reproducibility, initialize numpy, cp, ...
seed_init = config.get("seed_init", 42)

random.seed(seed_init)
np.random.seed(seed_init)

if device == "cuda:0":
    cp.random.seed(seed_init)
# --------------------------------


# --------------------------------
# --- load and prepare data
genotype_data = pd.read_csv(genotype_path, sep=r"\s+")
X = genotype_data.iloc[:, 6:]
Y = (genotype_data["PHENOTYPE"] - 1).astype(int)

# drop SNPs that is missing more than 0.98 % in one of the population
cases    = X[Y == 1]
controls = X[Y == 0]

# --- Store the columns names, and convert to idx
# The convertion netween different data format will delete the features name
# Important for the step2
feature_names = X.columns.tolist()
feature_to_idx = {f: i for i, f in enumerate(feature_names)}
# --------------------------------


# --------------------------------
# read rsid mapping to collect real position : chr and pos
# ultimate when mapping variants to dbSNP
rsid_mapping_ = pd.read_csv(rsid_mapping_path, sep="\t")
# --------------------------------


# --------------------------------
# ---  Define max_bin for quantile dmatrix
# max_bin of xgboost parameters and "quantile" dmatrix are 2 differents configuration, that are related
# They have to match
# The inner default max_bin for quantile dmatrix is 256
max_bin_qd = 256

if set_max_bin == "yes" : 
    max_bin_qd = 128
# --------------------------------


# --------------------------------
# This script splits the data by features
# For the features splitting, create block of SNPs that are located within 1Mb
# In the attempt to avoid leakage between the vertical/features splits


def make_1mb_blocks(rsid_df, mb=1_000_000):
    blocks = np.zeros(len(rsid_df), dtype=int)
    current_block = 0

    prev_chr = None
    prev_pos = None

    for i, row in rsid_df.iterrows():
        chr_, pos = row["chr"], row["pos"]

        if chr_ != prev_chr:
            current_block += 1
        else:
            if abs(pos - prev_pos) > mb:
                current_block += 1

        blocks[i] = current_block
        prev_chr, prev_pos = chr_, pos
    return blocks

blocks_snps    = make_1mb_blocks(rsid_mapping_)
nb_blocks_snps = np.unique(blocks_snps).shape[0]


# - Randomly assign blocks to fold
# - The random assignment might affect the performance
# One fold will be hold for test, one for validation and the rest for training

n_folds = nb_snps_folds
unique_blocks = np.unique(blocks_snps)


def define_input_data(shuffle_input_seed_i) :
    #np.random.seed(rd_)
    #np.random.shuffle(unique_blocks)

    rng = np.random.RandomState(shuffle_input_seed_i)   # reproducible RNG per seed
    shuffled_blocks = rng.permutation(unique_blocks) 

    # map block into fold index
    fold_block_map = {}
    for i, block_id in enumerate(shuffled_blocks):
        fold_block_map[block_id] = i % n_folds
    fold_counts = Counter(fold_block_map.values())

    # map snps into fold
    folds_snps = defaultdict(list)

    for snp_idx, block_id in enumerate(blocks_snps):
        fold_id = fold_block_map[block_id]
        folds_snps[fold_id].append(snp_idx)
    return folds_snps

# --------------------------------


# --------------------------------
#  - split data by sample to rank, build and test sets
# In this step1 script, only the ranking set is used in order to select
# the best features.
# It is important to keep the splitting rate for setp2


X_train_temp, X_test, Y_train_temp, Y_test = train_test_split(X, Y, test_size=test_size, stratify=Y, random_state=rd_state_test)
X_rank, X_build, Y_rank, Y_build = train_test_split(X_train_temp, Y_train_temp, test_size=train_build_size, 
                                                    stratify=Y_train_temp, random_state=rd_state_build)

if device == "cuda:0":
    X_rank, Y_rank = cp.array(X_rank.values), cp.array(Y_rank.values)
    X_build, Y_build = cp.array(X_build.values), cp.array(Y_build.values)
    X_test, Y_test   = cp.array(X_test.values), cp.array(Y_test.values)

# convert to numpy useful when computing performance
Y_test_np = Y_test.copy()
Y_rank_np = Y_rank.copy()
if device == "cuda:0":
    Y_test_np = cp.asnumpy(Y_test)
    Y_rank_np = cp.asnumpy(Y_rank)

# --------------------------------


# --------------------------------
# --- Define objective function for hyper-parameter tuning
# - The performance during the HP is evaluated by MCC

# this is time consuming, for such complex model, I will keep the mcc_eval simple
def mcc_eval(model, Y_val, dvalid, num_boost_i):
    # Test multiple threshold, because in some model MCC is weaker, but AUC greater
    # so may be the problem is on the MCC threshold
    thresholds = np.linspace(0.4, 0.65, 5)

    # compute the prediction for each iteration in num_boost_i
    preds = model.predict(dvalid, iteration_range=(0, num_boost_i))

    if device=="cuda:0" :
        y_true = cp.asnumpy(Y_val)
        preds  = cp.asnumpy(preds)

    best_mcc = -1
    for t in thresholds:
        y_pred_label = (preds > t).astype(int)
        mcc = matthews_corrcoef( y_true,  cp.asnumpy(y_pred_label))

        if mcc > best_mcc:
            best_mcc = mcc
    return best_mcc

#def mcc_eval(model, Y_val, dvalid, num_boost_i):
#    # compute the prediction for each iteration in num_boost_i
#    preds = model.predict(dvalid, iteration_range=(0, num_boost_i))
#    y_pred_label = (preds > 0.5).astype(int)
#    mcc = matthews_corrcoef( cp.asnumpy(Y_val),  cp.asnumpy(y_pred_label))
#    return mcc


def func_manual_xgb_cv(params, num_boost,
                         x_train_set, y_train_set, 
                         margin_train,
                         nb_fold_cv, device) :
    
    mcc_curves = []
    skf = StratifiedKFold(n_splits=nb_fold_cv, shuffle=True, random_state=rd_state_test)  

    # manually split data here for hyper-parameter tuning CV
    # convert the split to QuantileDMatrix
    if device=="cuda:0" :
        np_x_train_set = cp.asnumpy(x_train_set)
        np_y_train_set = cp.asnumpy(y_train_set)
    else :
        np_x_train_set = x_train_set.copy()
        np_y_train_set = y_train_set.copy()

    for cv_train_idx, cv_val_idx in skf.split(np_x_train_set, np_y_train_set):
        if device=="cuda:0" :

            cv_X_train, cv_X_val = x_train_set[cv_train_idx], x_train_set[cv_val_idx]
            cv_Y_train, cv_Y_val = y_train_set[cv_train_idx], y_train_set[cv_val_idx]
        else :
            # I think if it is not a cuda, i need to set iloc
            cv_X_train, cv_X_val = x_train_set.iloc[cv_train_idx], x_train_set.iloc[cv_val_idx]
            cv_Y_train, cv_Y_val = y_train_set.iloc[cv_train_idx], y_train_set.iloc[cv_val_idx]

        cv_dtrain = xgb.QuantileDMatrix(cv_X_train, label=cv_Y_train, max_bin=max_bin_qd)
        cv_dvalid = xgb.QuantileDMatrix(cv_X_val, label=cv_Y_val, max_bin=max_bin_qd)

        # - set the base margin
        if device=="cuda:0" :
            if margin_train is not None:
                cv_dtrain.set_base_margin(margin_train[cv_train_idx])
                cv_dvalid.set_base_margin(margin_train[cv_val_idx])

        model = xgb.train( params=params, 
                            dtrain=cv_dtrain,
                            num_boost_round=num_boost,
                            verbose_eval=False, 
                        )   
        # Get the mcc curve as in xgb.cv, it will refers to the best itereation
        fold_mcc_curve = []
        for num_boost_i in range(1, num_boost + 1, 2):    
            cv_mcc_boost_i = mcc_eval(model, cv_Y_val, cv_dvalid, num_boost_i)
            fold_mcc_curve.append(cv_mcc_boost_i)
        mcc_curves.append(fold_mcc_curve)

    mcc_curves = np.array(mcc_curves)
    return mcc_curves


# -- For each block of SNPs, run hyper-parameters tuning
# - First, define the search space
search_space = {
    'max_depth': hp.quniform('max_depth', 2, 10, 1),
    'eta'      : hp.loguniform("eta", np.log(0.01), np.log(0.10)),
    'gamma'    : hp.uniform("gamma", 0.2, 3),
    'reg_lambda' : hp.uniform("reg_lambda", 0,2),
    'colsample_bytree' : hp.uniform("colsample_bytree", 0.4, 1.0),
    'min_child_weight' : hp.quniform('min_child_weight', 0, 7, 1),
    'subsample'  : hp.uniform("subsample",0.4,0.95),
    "num_boost_round": hp.quniform("num_boost_round", 500, 1200, 100),
}

# Initiate base_margin by using base_score
init_base_score = Y_rank_np.sum()/Y_rank_np.shape[0]


## This chose the best first mcc
#def func_early_stop (best_iter_raw, mean_mcc_curve, best_mcc) :
#    early_stop_tolerance = 0.001
#    indx_best_iter = 0
#    for i in range(best_iter_raw + 1):
#        if mean_mcc_curve[i] >= best_mcc - early_stop_tolerance:
#            indx_best_iter = i 
#            break
#    return indx_best_iter

# Choose the earliest iteration after which the MCC stays close 
# to the optimum for several consecutive evaluations.
def func_early_stop(best_iter_raw, mean_mcc_curve,
                    best_mcc,
                    patience=5):
    tolerance = max( 0.002,0.01 * best_mcc)
    threshold = best_mcc - tolerance

    for i in range(best_iter_raw + 1):
        end = min(i + patience, len(mean_mcc_curve))

        if np.all(mean_mcc_curve[i:end] >= threshold):
            return i
    return best_iter_raw

# - Second, define the objective function
def xgb_objective(space, x_train_set, y_train_set, margin_train, mcc_storage_fold):

    params = space.copy()

    # extract num_boost_round
    num_boost = int(params.pop("num_boost_round"))
    params['max_depth'] = int(params['max_depth']) 

    #if margin_train is not None :
    #    params.update({"objective": "binary:logistic", 
    #                    "eval_metric": "logloss", 
    #                    "tree_method": "hist",     # required backend
    #                    "device": device,
    #                    "n_jobs": n_jobs, 
    #                    })
    #elif margin_train is None :
    params.update({"objective": "binary:logistic", 
                        "eval_metric": "logloss", 
                        "tree_method": "hist",     # required backend
                        "device": device,
                        "n_jobs": n_jobs,
                        "base_score": init_base_score
                        })

                    
    nb_fold_cv = 4
    mcc_curves = func_manual_xgb_cv(params, num_boost, 
                                    x_train_set, y_train_set,
                                    margin_train, 
                                    nb_fold_cv, device)


    #mean_mcc_curve = mcc_curves.mean(axis=0)
    #best_iter = int(np.argmax(mean_mcc_curve) + 1)
    #best_mcc  = float(np.max(mean_mcc_curve))

    # - Set an early stopping function
    # For avoiding overfitting model
    # choose earliest iteration that is “close enough” to the best
    # but not the highest pick, it can be noisy
    mean_mcc_curve = mcc_curves.mean(axis=0)
    best_iter_raw  = int(np.argmax(mean_mcc_curve))
    best_mcc  = mean_mcc_curve[best_iter_raw]

    indx_best_iter = func_early_stop (best_iter_raw, mean_mcc_curve, best_mcc)
    best_iter = 1 + 2 * indx_best_iter # +2 because the curve is skipped every 2

    # store everything
    mcc_storage_fold.append({
        "params": params,
        "num_boost_round": num_boost, #"early_stopping_rounds": early_stop,
        "best_mcc": best_mcc,
        "best_iter": best_iter
    })

    return {'loss': -best_mcc, 'status': STATUS_OK}
# --------------------------------


# --------------------------------
def train_block(X_train, Y_train, margin_train, params, num_boost_round) :

    dtrain = xgb.QuantileDMatrix(X_train, label=Y_train)

    if margin_train is not None:
        dtrain.set_base_margin(margin_train)

    model = xgb.train( params=params, dtrain=dtrain, num_boost_round=num_boost_round)

    y_predict = model.predict(dtrain, output_margin=True)
    return model, y_predict 
# --------------------------------


# --------------------------------
def find_mcc_threshold(y_true, y_prob, thresholds=np.linspace(0.4, 0.65, 10)):
    best_t = 0.5
    best_mcc = -1

    if device == "cuda:0":
        y_true_np = cp.asnumpy(y_true)
        y_prob_np = cp.asnumpy(y_prob)

    for t in thresholds:
        y_pred_label = (y_prob_np > t).astype(int)

        ## convert to numpy
        #if device == "cuda:0":
        #    y_pred_label = cp.asnumpy(y_pred_label )
        mcc = matthews_corrcoef(y_true_np, y_pred_label)

        if mcc > best_mcc:
            best_mcc = mcc
            best_t = t

    return best_mcc, best_t


def func_eval_test(model, X_test, Y_test, margin_test) :
    # first, update margin for test before computing performance

    dtest = xgb.QuantileDMatrix(X_test, label=Y_test)


    if margin_test is not None:
        dtest.set_base_margin(margin_test)

    y_test_pred_ = model.predict(dtest, output_margin=True)

    performance, threshold_mcc = find_mcc_threshold(Y_test, y_test_pred_)

    #y_test_proba_ = expit(y_test_pred_)  # convert logits to probabilities
    #y_test_class_ = (y_test_proba_ > 0.5).astype(int)
    #y_test_class_ = (y_test_pred_ > 0).astype(int)
    #y_test_class_ = (y_test_pred_ > threshold_mcc ).astype(int)

    #if device == "cuda:0":
    #    y_test_class_ = cp.asnumpy(y_test_class_)

    #performance      = matthews_corrcoef(Y_test_np, y_test_class_)
    return y_test_pred_, performance


# --------------------------------


# --------------------------------
def compute_baseline_block(X_train, Y_train,
                           X_test, Y_test, 
                           margin_train, margin_test,
                           params) :

    base_params = params.copy()
    num_boost_round = 100 
    model_base, y_train_pred_base = train_block(X_train, Y_train,
                                                margin_train, base_params,
                                                num_boost_round)

    # - compute performance baseline
    # - first, set the margin for the test
    y_test_pred_base, performance = func_eval_test(model_base, X_test, Y_test, margin_test)

    return model_base, y_train_pred_base, y_test_pred_base, performance
# --------------------------------

# -- For each block of SNPs, run hyper-parameters tuning

# --------------------------------
# - Perform the hyper-parameter tuning
def run_hp_tuning(x_train_set, y_train_set, margin_train, mcc_storage_fold) :
    trials = Trials()
    best_hyperparams = fmin(fn=lambda space: xgb_objective(space, x_train_set, y_train_set,
                                                         margin_train, mcc_storage_fold), 
                            space=search_space,
                            algo=tpe.suggest,
                            max_evals=iteration_evals,
                            trials=trials, 
                            return_argmin=False) #early_stop_fn=no_progress_loss(20)

    best_run = max(mcc_storage_fold, key=lambda x: x["best_mcc"])
    # - Prepare final parameters
    best_params = best_run["params"].copy()
    best_params["max_depth"]        = int(best_params["max_depth"])
    best_params["min_child_weight"] = int(best_params["min_child_weight"])
    
    best_params["best_iter"] = best_run["best_iter"]


    return best_params
# --------------------------------


# --------------------------------
# - For each fold, write the parameters

def func_write_parameter( mcc_storage_fold, param_out, repeat_id, filename = "test") :
    def json_converter(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        elif isinstance(o, (np.floating,)):
            return float(o)
        elif isinstance(o, (np.ndarray,)):
            return o.tolist()
        else:
            return str(o)

    with open(f"{param_out}/{repeat_id}/{filename}.json", "w") as f:
        json.dump(mcc_storage_fold, f, indent=2, default=json_converter)

    return
# --------------------------------


# --------------------------------
# - For each  fold, compute feature importance
def run_shap_importance(model, x_train_set):
    # compute SHAP value
    explainer = shap.TreeExplainer(model)

    shap_vals = explainer.shap_values(x_train_set)

    # - For ranking feature
    # Compute relative feature contribution per individual
    abs_shap  = np.abs(shap_vals)
    kappa_individual = abs_shap / abs_shap.sum(axis=1, keepdims=True)+ 1e-10  # shape: (n_samples, n_features)

    # Average over individuals to get model-level RFC
    fold_shap = kappa_individual.mean(axis=0)  # shape: (n_features,)
    #all_model_kappa.append(kappa_model)
    return fold_shap
# --------------------------------


# --------------------------------
# - Run HP on the rank set (that has not been partitionned by features)
# Tuning per fold takes a lot of time and there is no big difference in the performance
# - The tuned HP parameters on the whole rank set, is defined as "baseline" for the partionned sets.

# no margin refinement is used here margin=None
# in comparaison to the first version, here I do not tune parameters per fold
# the tuned model seems to perform less better than the "base" model (where the parameters were tuned across all model)
# (one reason, size of perfold data. But I still don't get why this script worked before)
# Here, for the base define simple parameters
# Then parameters for the refined model is tuned but across all data, not per fold

in_time = time.time()

mcc_storage_rank = []

if set_max_bin == "yes" :
    base_params = { "objective": "binary:logistic", 
                    "eval_metric": "logloss",
                    "tree_method": "hist",
                    "max_bin" : 128,

                    "nthread": n_jobs,
                    "device": device }
else :
    base_params = { "objective": "binary:logistic", 
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "n_jobs": n_jobs,
                        "device": device }

tuned_params = run_hp_tuning( X_rank, Y_rank, None, mcc_storage_rank)
if set_max_bin == "yes" :
    tuned_params.update({ "objective": "binary:logistic", 
                    "eval_metric": "logloss",
                    "tree_method": "hist",
                    "max_bin" : 128,
                    "nthread": n_jobs,
                    "device": device })
else :
    tuned_params.update({ "objective": "binary:logistic", 
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "n_jobs": n_jobs,
                        "device": device })

best_iter = int(tuned_params.pop("best_iter")) 

# - Save tuned parameters
func_write_parameter(mcc_storage_rank, param_out, repeat_id,
                                 filename = f"hp_tuning_shuffled_feat_{n_folds}")



# --------------------------------
# I tried to run here in parallel, but it crashes with cuda
# i can use spawn but it will eventually crash due to memory
# best option: run sequentially

# - Execute
# - The SNPs partition are shuffle multiple time
# - For each shuffle, generate models
# [17, 42, 91, 103, 171]
snps_shuffle_rd = give_shuffle_snps
if len(snps_shuffle_rd) == 0 :
    snps_shuffle_rd = np.random.choice(np.arange(11, 301), 5, replace=False)


results = []
for enum_seed, shuffle_input_seed_i in enumerate(snps_shuffle_rd) :
    folds_snps = define_input_data(shuffle_input_seed_i)

    # The initialization of the margin will be executed for each starting of the shuffled input
    margin_train_base = None
    margin_test_base  = None

    margin_train = None
    margin_test  = None

    col_perf_base  = []
    col_perf_tuned = []

    local_shap_accumulator = defaultdict(list)
    local_shap_fold  = defaultdict(list)
    best_hyperparams = 0

    print(f"--- Running the {enum_seed+1} ---")

    # Each input data are splitted in X fold
    for fold_id in list(range(n_folds)) :
        fold_snps_i = folds_snps[fold_id]

        ## - take the name of SNPs from index (not using index directly or it generates error)
        #cols_name   = X.columns[fold_snps_i]
        #cols_name_idx = [feature_to_idx[f] for f in cols_name]

        x_train_set = X_rank[:,fold_snps_i].copy()
        x_test_set  = X_test[:,fold_snps_i].copy()

        # ------------------ Baseline -------------------
        model_base, y_train_pred_base, y_test_pred_base, perf_base = compute_baseline_block(x_train_set, Y_rank,
                                                                                            x_test_set, Y_test,
                                                                                            margin_train_base, margin_test_base,
                                                                                            base_params)

        # ---------------- Compute hyper-paramters tuning ------------------

        if margin_train is None :
            tuned_params.update({ "objective": "binary:logistic", 
                            "eval_metric": "logloss",
                            "tree_method": "hist",
                            "n_jobs": n_jobs,
                            "device": device, 
                            "base_score": init_base_score })

        # - train with the best parameters
        model_, y_pred_train = train_block(x_train_set, Y_rank, margin_train, tuned_params, num_boost_round=best_iter)

        # - test - computing performance
        y_test_pred_, performance_hp = func_eval_test(model_, x_test_set, Y_test, margin_test)


        margin_train_base = y_train_pred_base 
        margin_test_base  = y_test_pred_base

        margin_train = y_pred_train 
        margin_test   = y_test_pred_

        # ------------ Run SHAP -------
        cols_name = X.columns[fold_snps_i]
        fold_shap = run_shap_importance(model_, x_train_set)
        for snp, shap_val in zip(cols_name, fold_shap): 
            local_shap_accumulator[snp].append(shap_val)
            local_shap_fold[snp].append(fold_id)

        col_perf_base.append(perf_base)
        col_perf_tuned.append(performance_hp)

    results.append({
    "seed": shuffle_input_seed_i,
    "perf_base": np.array(col_perf_base),
    "perf_tuned": np.array(col_perf_tuned),
    "shap": local_shap_accumulator,
    "shap_fold": local_shap_fold,
    })

out_time = time.time()
elapsed = out_time - in_time
hours = elapsed // 3600
minutes = (elapsed % 3600) / 60  
print(f"Total tuning time: {hours}h:{minutes}") 

# --------------------------------



# --------------------------------
#with Pool(processes=len(snps_shuffle_rd)) as pool:
#    results = pool.map(func_execute_for_each_shuffle, snps_shuffle_rd)
# --------------------------------



# --------------------------------
# - Importance of the features are computed, on each model
# - Aggregate these importance into one value
# -- For that:
# - Normalize the SHAP value inside each fold
# Because the last fold tends to have more important SHAP

# -- Merge result 
seed_shap_rankings = {}
performance_tuned = []
performance_base = []

for res in results:
    performance_tuned.append(res["perf_tuned"])
    performance_base.append(res["perf_base"])

    one_shuffled_ = []
    
    for snp, vals in res["shap"].items():
        shap_value = abs(vals[0])

        folds = res["shap_fold"][snp][0]

        one_shuffled_.append({"snp": snp, 
                             "shap": shap_value, 
                             "fold": folds})
 
    df = pd.DataFrame(one_shuffled_).sort_values("shap", ascending=False)
    seed_shap_rankings[ res["seed"] ] = df


# -- Normalize
seed_shap_rankings_norm = {}

for enum_i, (seed, df) in enumerate(seed_shap_rankings.items()):
    df = df.copy()
    
    df["shap_norm"] = (
        df.groupby("fold")["shap"]
          .transform(lambda x: (x - x.min()) / (x.max() - x.min() + 1e-12))
    )

    # rank each shuffle
    df = df.sort_values("shap_norm", ascending=False)
    
    seed_shap_rankings_norm[seed] = df


# -- Rank
norm_mean_shap_df = ( pd.concat(seed_shap_rankings_norm, ignore_index=True)
                .groupby("snp", as_index=False)["shap_norm"]
                .mean()
                .sort_values("shap_norm", ascending=False)
) 

# - rename so i can use the same script as with the model colrow
feature_ranking = norm_mean_shap_df.rename( columns={"shap_norm": "relative_contribution"} )

# -  store baseline performance in a file
pd.DataFrame(np.array(performance_base)).to_csv(f"{param_out}/{repeat_id}/baseline_mcc.txt",sep="\t", index=False, header=False)
pd.DataFrame(np.array(performance_tuned)).to_csv(f"{param_out}/{repeat_id}/tuned_mcc.txt",sep="\t", index=False, header=False)

# - Save the feature importance ranking
#feature_ranking = norm_mean_shap_df.copy()

feature_ranking.to_csv(f"{param_out}/{repeat_id}/feature_rank.tsv", sep='\t', index=None  )


#feature_ranking = ( pd.DataFrame.from_dict(final_shap, orient="index",
#                                           columns=["relative_contribution"])
#                    .rename_axis("feature")
#                   .sort_values("relative_contribution", ascending=False)
#                  )
# --------------------------------


# --------------------------------
# - Generate plot
fig = plt.figure(figsize=(6, 4))

cmap = plt.colormaps['rainbow']

# Take colors at regular intervals spanning the colormap.
colors = cmap(np.linspace(0, 1, len(performance_base)))

for i, (x_base, x_hp) in enumerate(zip(performance_base, performance_tuned)):
    plt.plot(x_base, "--", color=colors[i], alpha=0.5)
    plt.plot(x_hp, "-", color=colors[i], label=f"shuffle {i+1}")

xtick_positions = list(range(len(performance_base[0])))
xtick_labels = list( range(1, len(performance_base[0])+1))

plt.xlabel("Folds");
plt.ylabel("Performance");
plt.legend(framealpha=0.5)

plt.xticks(xtick_positions, xtick_labels);

plt.tight_layout()
plot_path = f"{param_out}/{repeat_id}/mcc_s1_medvedev_{disease_name}.png"
plt.savefig(plot_path, dpi=150)
plt.close()


# --------------------------------
# --- Write log file
# #mcc_baseline, mcc_score_final, #auc_baseline, auc_score_final,
def write_log(log_file, config, plot_path, hours, minutes ):
    with open(f"{param_out}/{repeat_id}/{log_file}", "w") as f:
        f.write("==== RUN INFO ====\n")
        f.write(f"Date: {datetime.now()}\n\n")

        f.write("---- INPUT PARAMETERS ----\n")
        json.dump(config, f, indent=4)
        f.write("\n\n")

        f.write("\n---- DATA INFO ----\n")
        f.write(f"Samples: {len(Y)}\n")
        f.write(f"Cases: {(Y==1).sum()}\n")
        f.write(f"Controls: {(Y==0).sum()}\n")
        f.write(f"Features: {X.shape[1]}\n\n")
        f.write(f"Ranking set: {X_rank.shape}\n")
        f.write(f"Build set: {X_build.shape}\n")
        f.write(f"Final test set: {X_test.shape}\n")

        f.write("---- FOLDS DATA INFO ----\n")
        f.write(f" The features (SNPs) is shuffled {len(snps_shuffle_rd)} times.\n ")
        f.write(f" The shuffle seed are randomly choosed. For this training, seeds {snps_shuffle_rd} were employed")
        f.write(f" For each shuffle, the data is splitted vertically (across the SNPs) into {nb_snps_folds} folds.\n ")
        f.write(f"SNPs between folds are separated by 1Mb distance.")
        f.write("\n\n")

        f.write("---- BEST PARAMETERS FOR EACH FOLD----\n")
        f.write(f"The best parameters are saved in the directory\n{param_out}/{repeat_id}\n")
        f.write(f"with the pattern name: hp_tuning_shuffled_feat_x200_shuffled_input_tunedall_seed_X_Y. X is the assigned random seed and Y the fold ID when splitted vertically \n\n")

        f.write("-------- MCC ---------\n")
        f.write(f"The baseline mcc for each fold is saved in the filename :\n")
        f.write(f"mcc_baseline.txt\n\n")
        f.write(f"The tuned mcc for each fold is saved in the file:\n")
        f.write(f"tuned_mcc.txt")
        f.write("\n\n")

        f.write("-------- AUC ---------\n")
        f.write(f"The baseline auc for each fold is saved in the file:\n")
        f.write(f"baseline_mcc.txt \n\n")
        f.write(f"The tuned auc for each fold is saved in the file:\n")
        f.write(f"tuned_mcc.txt")
        f.write("\n\n")

        f.write("-------- SHAP importance ---------\n")
        f.write(f"The SHAP importance data are stored are:\n")
        f.write(f"{param_out}/{repeat_id}/feature_rank_medvedev.tsv")
        f.write("\n\n")

        f.write(f"---- Image saved at\n{plot_path} \n")

        
        f.write("\n\n")
        f.write(f"---- Total tuning time: {hours:.0f}h {minutes:.2f}m")

# #name_baseline_mcc_output, name_tuned_mcc_output, #name_baseline_auc_output, name_tuned_auc_output,
write_log( log_file, config, plot_path, hours, minutes)





