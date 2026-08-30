"""
config.py
---------
Central configuration for the Enhanced Road Accident Risk Prediction Pipeline.
Paper: "Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction"
Authors: Md. Farhan Hasin Anik, Pitom Ghosh | SUST CSE ML Lab
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# PATH CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(BASE_DIR, "data")
SRC_DIR      = os.path.join(BASE_DIR, "src")
MODELS_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
FIGURES_DIR  = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR   = os.path.join(RESULTS_DIR, "tables")

CLEANED_CSV  = os.path.join(DATA_DIR, "cleaned_accident_dataset.csv")
ML_READY_CSV = os.path.join(DATA_DIR, "ml_ready_accident_dataset.csv")

# ─────────────────────────────────────────────────────────────────────────────
# TARGET VARIABLE CONFIGURATION (Scientifically Formulated 3-Tier Risk)
# ─────────────────────────────────────────────────────────────────────────────
# 0 = Low Risk (Property damage / minor vehicle collision)
# 1 = Medium Risk (Moderate injury collision)
# 2 = High Risk (Fatal or extensive severe casualty)
TARGET_COL   = "target_risk_3tier"
TARGET_NAMES = ["Low Risk", "Medium Risk", "High Risk"]

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENTAL SPLIT CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SPLIT_COL   = "temporal_split"
TRAIN_LABEL = "train"
VAL_LABEL   = "val"
TEST_LABEL  = "test"

# Stratified Holdout Test Size (for prospective validation benchmark)
TEST_SIZE    = 0.20
RANDOM_STATE = 42
CV_FOLDS     = 5

# ─────────────────────────────────────────────────────────────────────────────
# PUBLICATION GRAPHICS
# ─────────────────────────────────────────────────────────────────────────────
DPI = 300
FIG_FORMAT = "png"
