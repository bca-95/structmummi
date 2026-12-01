#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import argparse
import json
import os

# --------------------------------
# - This read the config file that contain the input_file in genotype matrix file
# and all parameters that need to be set (see below) 
# This script has been created when variants are labels to rsid, and this aims to
# extract their coordinate from the plink file used to generated the genotype matrix
# But now, in the preprocessing steps, the varaints are named after their coordinate
# Still include this script, because it has been set in the training script
# and the training script does not sparse the variant name to chr, pos, ...

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()

# --------------------------------
# --- Load the input variables
with open(args.config) as f:
    config = json.load(f)


genotype_path = config["genotype_path"]
bim_path = config["bim_path"]
dir_out  = config["dir_out"]

# -load data
genotype_data = pd.read_csv(genotype_path, sep=r"\s+")
genotype_data = genotype_data.iloc[:, 6:]


# - read bim file 
bim_ = pd.read_csv(bim_path, sep='\t', header=None)
bim_.columns = ["chr", "rsid", "cm", "pos", "allele1", "allele2"]
bim_ = bim_.drop_duplicates(subset="rsid")

snp_cols = genotype_data.columns.tolist()
# Remove the 2 last characters to match with bim_ file
snp_cols = [ele.split("_")[0] for ele in snp_cols]

map_df = bim_.set_index("rsid").loc[snp_cols, ["chr", "pos"]].reset_index()

map_df.to_csv(os.path.join(dir_out, "rsid_realposition_map.txt"), index=False, sep="\t")

