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
nb_sample_folds  = config.get("nb_sample_folds", 4)
rd_state_test  = config.get("rd_state_test", 42)
rd_state_build  = config.get("rd_state_build", 42)

n_jobs    = config["n_jobs"]
device    = config.get("device", "cuda:0")
set_max_bin = config.get("set_max_bin", "no")
iteration_evals = config["iteration_evals"]
repeat_id = config["repeat_id"]
give_rd_shuffle = config.get("give_rd_shuffle", [])

log_file  = config.get("log_file_s1", "ouput_log_s1.txt")
disease_name=config.get("disease_name", "diseaseX")
# --------------------------------

# --------------------------------


# --------------------------------
# --- load and prepare data
genotype_data = pd.read_csv(genotype_path, sep=r"\s+")
X = genotype_data.iloc[:, 6:]
Y = (genotype_data["PHENOTYPE"] - 1).astype(int)

# drop SNPs that is missing more than 0.98 % in one of the population
cases    = X[Y == 1]
controls = X[Y == 0]

# --------------------------------


# --------------------------------
# read rsid mapping to collect real position : chr and pos
# ultimate when mapping variants to dbSNP
rsid_mapping_ = pd.read_csv(rsid_mapping_path, sep="\t")

# --------------------------------


# --------------------------------
# This script splits the data by samples AND by features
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


## Create dmatrix, quantile dmatrix is a lighter version, avoid gpu explosion
# For this model, quantile can not be used as it can not be splitted
#qd_rank  = xgb.QuantileDMatrix(X_rank, label=Y_rank)
#qd_build = xgb.QuantileDMatrix(X_build, label=Y_build)
#qd_test  = xgb.QuantileDMatrix(X_test, label=Y_test)

# convert to numpy useful when computing performance
Y_test_np = Y_test.copy()
# --------------------------------


# --------------------------------
# - Compute baseline for eachh small data set (splitted by col and row)

def run_baseline_perblocks(X_train_set) :

    if set_max_bin == "yes" :
        params_baseline = { "objective": "binary:logistic", 
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "max_bin" : 128,
                        "nthread": n_jobs,
                        "device": device }
    else :
        params_baseline = { "objective": "binary:logistic", 
                            "eval_metric": "logloss",
                            "tree_method": "hist",
                            "n_jobs": n_jobs,
                            "device": device }

    baseline_model  = xgb.train( params_baseline, X_train_set, num_boost_round=120)

    return baseline_model
# --------------------------------


# --------------------------------
# --- Define objective function for hyper-parameter tuning
# - The performance during the HP is evaluated by MCC
#def mcc_eval(y_pred, dtrain):
#    y_true = dtrain.get_label()
#    y_pred_label = (y_pred > 0.5).astype(int)  # threshold at 0.5
#    mcc = matthews_corrcoef(y_true, y_pred_label)
#    return 'mcc', mcc

#def mcc_eval(model, Y_val, dvalid, num_boost_i):
#    # compute the prediction for each iteration in num_boost_i
#    preds = model.predict(dvalid, iteration_range=(0, num_boost_i))
#    y_pred_label = (preds > 0.5).astype(int)
#    mcc = matthews_corrcoef( cp.asnumpy(Y_val),  cp.asnumpy(y_pred_label))
#    return mcc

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


# --- Define a manual CV for xbg
# The xgb.cv does crush when performed on gpu 
def func_manual_xgb_cv(params, num_boost,
                         x_train_set, y_train_set, 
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

        cv_dtrain = xgb.QuantileDMatrix(cv_X_train, label=cv_Y_train)
        cv_dvalid = xgb.QuantileDMatrix(cv_X_val, label=cv_Y_val)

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
def xgb_objective(space, x_train_set, y_train_set, mcc_storage_fold):

    params = space.copy()

    # extract num_boost_round
    num_boost = int(params.pop("num_boost_round"))
    params['max_depth'] = int(params['max_depth']) 

    params.update({"objective": "binary:logistic", 
                "eval_metric": "logloss", 
                    "tree_method": "hist",     # required backend
                    "device": device,
                    "n_jobs": n_jobs, 
                    })
    nb_fold_cv = 4
    mcc_curves = func_manual_xgb_cv(params, num_boost, 
                                    x_train_set, y_train_set, 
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
# - Perform the hyper-parameter tuning
def run_hp_tuning(x_train_set, y_train_set, mcc_storage_fold) :
    trials = Trials()
    best_hyperparams = fmin(fn=lambda space: xgb_objective(space, x_train_set, y_train_set, mcc_storage_fold), 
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
    
    best_params["best_iter"] = best_run["best_iter"] +1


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
# - Train model with the best hyperparameters for each fold
def func_training_with_bestHP(X_, best_params, best_nboost):

    final_model =  xgb.train(best_params, X_, num_boost_round=best_nboost)

    return final_model
# --------------------------------



# --------------------------------
def find_mcc_threshold(y_true, y_prob, thresholds=np.linspace(0.4, 0.65, 10)):
    best_t = 0.5
    best_mcc = -1

    if device == "cuda:0":
        y_true_np = cp.asnumpy(y_true)
        y_prob_np = cp.asnumpy(y_prob)
    else:
        y_true_np = y_true
        y_prob_np = y_prob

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

# --------------------------------


# --------------------------------
# - For each  fold, compute feature importance
def run_shap_importance(model, x_train_set):
    # compute SHAP value
    explainer = shap.TreeExplainer(model)

    if device == "cuda:0":
        x_train_set = cp.asnumpy(x_train_set)
    else:
        x_train_set = x_train_set
  
    shap_vals = explainer.shap_values(x_train_set)

    # - For ranking feature
    # Compute relative feature contribution per individual
    abs_shap  = np.abs(shap_vals)
    kappa_individual = abs_shap / (abs_shap.sum(axis=1, keepdims=True) + 1e-10)  # shape: (n_samples, n_features)

    # Average over individuals to get model-level RFC
    fold_shap = kappa_individual.mean(axis=0)  # shape: (n_features,)
    #all_model_kappa.append(kappa_model)
    return fold_shap

# --------------------------------


# --------------------------------
# - to save time, tune the HP outside of the fold
mcc_storage_rank = []
tuned_params = run_hp_tuning( X_rank, Y_rank, mcc_storage_rank)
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
                                 filename = f"hp_tuning_shuffled_feat_x200_{n_folds}")
# --------------------------------


# --------------------------------
snps_shuffle_rd = give_rd_shuffle
rng = np.random.default_rng(42) # this pick the same random number

if len(snps_shuffle_rd) == 0 :
    snps_shuffle_rd = rng.choice(np.arange(1, 201), 4, replace=False)

shap_accumulator    = defaultdict(list)
results_performance = [] 

in_time = time.time()

# 1st loop is the row folds --> split by rows or samples
# 2nd loop is the column folds --> split by the columns or SNPs
cv_fold = StratifiedKFold(n_splits=nb_sample_folds, shuffle=True, random_state=rd_state_test)

if device=="cuda:0" :
    np_Xrank = cp.asnumpy(X_rank)
    np_Yrank = cp.asnumpy(Y_rank)
else :
    np_Xrank = X_rank.copy()
    np_Yrank = Y_rank.copy()

# This is the column splits
for enum_seed, shuffle_input_seed_i in enumerate(snps_shuffle_rd) :
    print(f"--- Running the {enum_seed+1} ---")
    folds_snps = define_input_data(shuffle_input_seed_i)

    all_mcc_baseline = []
    all_mcc_HP       = []

    all_auc_baseline = []
    all_auc_HP       = []

    # Compute tuning for each fold
    for fold_col_id in range(n_folds):
        fold_snps_i = folds_snps[fold_col_id]

        x_block     = X_rank[:, fold_snps_i]

        # -----------------------------------------------
        # This is the row splits
        col_baseline_mcc = []
        col_baseline_auc = []
        col_hp_mcc = []
        col_hp_auc = []
        for row_i, (train_idx, val_idx) in enumerate(cv_fold.split( np_Xrank, np_Yrank )) :

            x_train_set, x_val_set = x_block[train_idx], x_block[val_idx]
            y_train_set, y_val_set = Y_rank[train_idx], Y_rank[val_idx]

            dx_train_set = xgb.QuantileDMatrix(x_train_set, label=y_train_set)
            dx_val_set   = xgb.QuantileDMatrix(x_val_set, label=y_val_set)

            # ------------------ Baseline -------------------
                           
            # - run baseline training for each fold
            # - then got the performance of the baseline model for each fold
            # - when computing mcc, a sklearn function, sklearn needs cpu, convert back to numpy
            # - For comparability with the tuned, run baseline on the CV dataset
            model_baseline = run_baseline_perblocks(dx_train_set) 
            y_proba_baseline = model_baseline.predict(dx_val_set)
            y_pred_baseline  = (y_proba_baseline > 0.5).astype(int)
            
            # ------------ Run annother training with the best HP -----------------
            # - run a new training based on the best parameters for each fold
            # - and udpdate residual_build_ for the future training
            model_with_hp = func_training_with_bestHP(dx_train_set, tuned_params, best_iter)

            y_proba_hp = model_with_hp.predict(dx_val_set)
            # -----------------------------------------------


            # ----------- Evaluate performance on HP data and baseline
            # Evaluate MCC on thresholded probabilities, not raw .predict()
            
            if device == "cuda:0":
                y_proba_baseline = cp.asnumpy(y_proba_baseline)
                y_val_set  = cp.asnumpy(y_val_set)
                y_proba_hp = cp.asnumpy(y_proba_hp)

            # - Baseline
            y_pred_baseline = (y_proba_baseline > 0.5).astype(int)
            mcc_baseline = matthews_corrcoef(y_val_set, y_pred_baseline)
            auc_baseline = roc_auc_score(y_val_set, y_proba_baseline)
                                
            col_baseline_mcc.append(mcc_baseline)
            col_baseline_auc.append(auc_baseline )

            # - HP
            _, t_ = find_mcc_threshold(y_val_set, y_proba_hp)                       
            y_pred_hp  = (y_proba_hp > t_).astype(int)

            mcc_with_hp = matthews_corrcoef(y_val_set, y_pred_hp)
            auc_with_hp = roc_auc_score(y_val_set, y_proba_hp)

            col_hp_mcc.append(mcc_with_hp)
            col_hp_auc.append(auc_with_hp)
            # -----------------------------------------------

            # ------------------  Compute feature importance ----------------------
            #if device == "cuda:0":
            #    x_train_set= cp.asnumpy(x_train_set)

            cols_name = X.columns[fold_snps_i]
            fold_shap = run_shap_importance(model_with_hp, x_train_set)

            for snp, shap_val in zip(cols_name, fold_shap): 
                shap_accumulator[snp].append(shap_val)

        all_mcc_baseline.append(np.array(col_baseline_mcc))
        all_mcc_HP.append(np.array(col_hp_mcc))
 
        all_auc_baseline.append(np.array(col_baseline_auc))
        all_auc_HP.append(np.array(col_hp_auc))

    results_performance.append({
        "seed": shuffle_input_seed_i,
        "baseline_mcc": all_mcc_baseline,
        "hp_mcc": all_mcc_HP,
        "baseline_auc": all_auc_baseline,
        "hp_auc": all_auc_HP,
    })




# -  store baseline performance in a file
def json_converter(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        elif isinstance(o, (np.floating,)):
            return float(o)
        elif isinstance(o, (np.ndarray,)):
            return o.tolist()
        else:
            return str(o)

with open(f"{param_out}/{repeat_id}/step1_performance_rowcol.json", "w") as f:
    json.dump(results_performance, f, indent=2, default=json_converter)


#name_baseline_mcc_output = f"{param_out}baseline_mcc_fold{nb_snps_folds}x{nb_sample_folds}.txt" 
#name_tuned_mcc_output    = f"{param_out}with_hp_mcc_fold{nb_snps_folds}x{nb_sample_folds}.txt"
#pd.DataFrame(np.array(all_mcc_baseline)).to_csv(name_baseline_mcc_output,sep="\t", index=False, header=False)
#pd.DataFrame(np.array(all_mcc_HP)).to_csv(name_tuned_mcc_output,sep="\t", index=False, header=False)

#name_baseline_auc_output = f"{param_out}baseline_auc_fold{nb_snps_folds}x{nb_sample_folds}.txt" 
#name_tuned_auc_output    = f"{param_out}with_hp_auc_fold{nb_snps_folds}x{nb_sample_folds}.txt"
#pd.DataFrame(np.array(all_auc_baseline)).to_csv(name_baseline_auc_output,sep="\t", index=False, header=False)
#pd.DataFrame(np.array(all_auc_HP)).to_csv(name_tuned_auc_output,sep="\t", index=False, header=False)

out_time = time.time()
elapsed = out_time - in_time
hours = elapsed // 3600
minutes = (elapsed % 3600) / 60  
# --------------------------------


# --------------------------------
# - The SHAP values of same snps across different sample splits are accumulated 
# - compute mean(abs(of SHAP))
#  SHOULD I NORMALIZE THE SHAP VALUES ACROSS THE VERTICAL FOLDS
# MAY BE NOT NEEDED AS I SHUFFLE THE VERTICAL FOLDS


final_shap = {}

for snp, vals in shap_accumulator.items():
    vals = np.abs(vals)

    mean_shap = np.mean(vals)
    std_shap  = np.std(vals)

    #score = mean_shap / (std_shap + 0.1 * mean_shap + 1e-6)
    #score = mean_shap * np.exp(-std_shap) #penalizes variance too aggressively when mean is small
    score = mean_shap / (std_shap + 1e-6)

    final_shap[snp] = {
    "score": score,
    "mean": mean_shap,
    "std": std_shap
}

df_shap = pd.DataFrame.from_dict(final_shap, orient="index")
df_shap.index.name = "snp"
df_shap = df_shap.reset_index()


feature_ranking = (
    df_shap[["snp", "score"]]
    .rename(columns={"score": "relative_contribution"})
    .sort_values("relative_contribution", ascending=False)
)

df_shap.to_csv(
    f"{param_out}/{repeat_id}/colrow_shap_stats_{nb_snps_folds}x{nb_sample_folds}.tsv",
    sep="\t",
    index=False
)

# - Write the contribution of each feature in a file, before features selection
feature_ranking.to_csv(f"{param_out}/{repeat_id}/feature_rank.tsv",
                                     sep='\t', index=None )
# --------------------------------


# --------------------------------

fig, axes = plt.subplots(len(results_performance), 1, figsize=(6, 8), sharex=True)

# set color
cmap = plt.colormaps['rainbow']
colors = cmap(np.linspace(0, 1, nb_sample_folds))

if len(results_performance) == 1:
    axes = [axes]

# For the plot, set a y_lim based on max_mcc + 0.1
all_max = 0
for res in results_performance:
    all_max = max(
        all_max,
        np.max(np.abs(res["baseline_mcc"])),
        np.max(np.abs(res["hp_mcc"]))
    )
y_max = all_max + 0.1

# plot
for shuffle_i, (ax, res) in enumerate(zip(axes, results_performance)):

    baseline_curves = np.array(res["baseline_mcc"]).T
    hp_curves = np.array(res["hp_mcc"]).T

    n_points_fold = baseline_curves.shape[1]


    #colors = cmap(np.linspace(0, 1, baseline_curves.shape[0]))

    for i in range(baseline_curves.shape[0]):
        ax.plot(baseline_curves[i], linestyle= "--", color=colors[i], alpha=0.4)
        ax.plot(hp_curves[i], linestyle= "-", color=colors[i], alpha=0.8)

    ax.grid(True)

    # set x_ticks with pace of 1 (0, 1, 2...)
    ax.set_xticks(np.arange(n_points_fold))
    ax.set_xticklabels(np.arange(n_points_fold))
    ax.tick_params(axis='both', labelsize=14)
    ax.set_ylim(0, y_max)

    ax.set_title(f"SNP shuffle {shuffle_i + 1}", fontsize=16)
    
    ax.set_ylabel("MCC", fontsize=16)

axes[-1].set_xlabel("SNP folds", fontsize=14)

plt.tight_layout()
plot_path = f"{param_out}/{repeat_id}/mcc_s1_rowcolsplit_{disease_name}.png"
plt.savefig(plot_path, dpi=150)
plt.close()
# --------------------------------
# --------------------------------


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
        f.write(f" The features (SNPs) is shuffled {len(give_rd_shuffle)} times.\n ")
        f.write(f" The shuffle seed are randomly choosed. For this training, seeds {snps_shuffle_rd} were employed")
        #f.write(f"Number of SNPs per fold\n")
        #for f_i in folds_snps:
        #    f.write(f"Fold {f_i}: {len(folds_snps[f_i])} SNPs\n")
        f.write(f"SNPs between folds are separated by 1Mb distance.")
        f.write("\n\n")

        f.write("---- BEST PARAMETERS FOR EACH FOLD----\n")
        f.write(f"The best parameters are saved in the directory\n{param_out}/{repeat_id}\n")
        f.write(f"with the pattern name: hp_tuning_x200_rowX_colY. X and Y represent the the splitting index \n\n")

        f.write("-------- MCC ---------\n")
        f.write(f"The baseline mcc for each fold is saved in the file:\n")
        #f.write(f"{mcc_baseline}\n\n")
        f.write(f"The tuned mcc for each fold is saved in the file:\n")
        #f.write(f"{mcc_score_final}")
        f.write("\n\n")

        f.write("-------- AUC ---------\n")
        f.write(f"The baseline auc for each fold is saved in the file:\n")
        #f.write(f"{auc_baseline}\n\n")
        f.write(f"The tuned auc for each fold is saved in the file:\n")
        #f.write(f"{auc_score_final}")
        f.write("\n\n")

        f.write("-------- SHAP importance ---------\n")
        f.write(f"The SHAP importance data are stored are:\n")
        f.write(f"{param_out}/{repeat_id}/feature_rank_rowcolsplit{nb_snps_folds}x{nb_sample_folds}.tsv")
        f.write("\n\n")

        f.write(f"---- Image saved at\n{plot_path} \n")

        
        f.write("\n\n")
        f.write(f"---- Total tuning time: {hours:.0f}h {minutes:.2f}m")

# #name_baseline_mcc_output, name_tuned_mcc_output, #name_baseline_auc_output, name_tuned_auc_output,
write_log( log_file, config, plot_path, hours, minutes)



