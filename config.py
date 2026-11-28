
"""
config.py
=========
Single source of truth for the Sentinel Federation project.

Privacy-Preserving Federated Learning
+ XGBoost
+ CKKS Homomorphic Encryption
+ Secure Aggregation
+ Blockchain
+ SHAP Explainable AI
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field
from typing import Dict, List


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    BASE_DIR, "dataset"
)

LOG_DIR = os.path.join(
    BASE_DIR, "logs"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs"
)

PLOTS_DIR = os.path.join(
    OUTPUT_DIR, "plots"
)

MODELS_DIR = os.path.join(
    OUTPUT_DIR, "models"
)

METADATA_DIR = os.path.join(
    OUTPUT_DIR, "metadata"
)

XAI_DIR = os.path.join(
    OUTPUT_DIR, "xai"
)

XAI_METADATA_DIR = os.path.join(
    METADATA_DIR, "xai"
)

for directory in [
    DATASET_DIR,
    LOG_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    MODELS_DIR,
    METADATA_DIR,
    XAI_DIR,
    XAI_METADATA_DIR,
]:
    os.makedirs(directory, exist_ok=True)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

LABEL_COLUMN = "Label"

# Three participating organizations / banks.

CLIENT_FILES: Dict[int, Dict[str, str]] = {

    1: {
        "X": os.path.join(
            DATASET_DIR,
            "client_1_X.csv",
        ),
        "y": os.path.join(
            DATASET_DIR,
            "client_1_y.csv",
        ),
    },

    2: {
        "X": os.path.join(
            DATASET_DIR,
            "client_2_X.csv",
        ),
        "y": os.path.join(
            DATASET_DIR,
            "client_2_y.csv",
        ),
    },

    3: {
        "X": os.path.join(
            DATASET_DIR,
            "client_3_X.csv",
        ),
        "y": os.path.join(
            DATASET_DIR,
            "client_3_y.csv",
        ),
    },
}


# Independent global test dataset.
# This dataset is not used for client training.

GLOBAL_TEST_X = os.path.join(
    DATASET_DIR,
    "X_test.csv",
)

GLOBAL_TEST_Y = os.path.join(
    DATASET_DIR,
    "y_test.csv",
)


# Partition configuration.

PARTITION_STRATEGY = "preassigned"

COMBINED_DATASET_PATH = os.path.join(
    DATASET_DIR,
    "combined.csv",
)

NON_IID_DIRICHLET_ALPHA = 0.5

LOCAL_VALIDATION_SPLIT = 0.15


# ============================================================
# FEDERATED LEARNING CONFIGURATION
# ============================================================

NUM_CLIENTS = 3

# Increased from 10 to 20 communication rounds.

COMMUNICATION_ROUNDS = 20

# Local boosting rounds for each client per communication round.

LOCAL_EPOCHS = 20

# All clients participate in every round.

PARTICIPATION_RATIO = 1.0

RANDOM_SEED = 42


# ============================================================
# XGBOOST CONFIGURATION
# ============================================================

@dataclass
class XGBConfig:

    learning_rate: float = 0.15

    max_depth: int = 6

    min_child_weight: int = 1

    subsample: float = 0.8

    colsample_bytree: float = 0.8

    reg_alpha: float = 0.1

    reg_lambda: float = 1.0

    n_jobs: int = -1

    tree_method: str = "hist"

    use_class_balancing: bool = True


XGB_CONFIG = XGBConfig()


# ============================================================
# HOMOMORPHIC ENCRYPTION CONFIGURATION
# ============================================================

@dataclass
class HEConfig:

    scheme: str = "CKKS"

    poly_modulus_degree: int = 8192

    coeff_mod_bit_sizes: List[int] = field(
        default_factory=lambda: [
            60,
            40,
            40,
            60,
        ]
    )

    global_scale_power: int = 40

    validation_atol: float = 1e-2


HE_CONFIG = HEConfig()


# ============================================================
# SECURE GLOBAL AGGREGATION
# ============================================================

# Weighted aggregation based on client sample counts.

AGGREGATION_WEIGHTING = "sample_count"


# ============================================================
# EXPLAINABLE ARTIFICIAL INTELLIGENCE
# ============================================================

XAI_ENABLED = True

# Increased from 5 to 30 features.

XAI_TOP_FEATURES = 30

XAI_BACKGROUND_SAMPLES = 100

XAI_MAX_EXPLANATION_ROWS = 1000


# ============================================================
# BLOCKCHAIN CONFIGURATION
# ============================================================

BLOCKCHAIN_DIR = os.path.join(
    BASE_DIR,
    "blockchain",
)

BLOCKCHAIN_FILE = os.path.join(
    BLOCKCHAIN_DIR,
    "blockchain.json",
)

BLOCKCHAIN_MODEL_REGISTRY_FILE = os.path.join(
    BLOCKCHAIN_DIR,
    "model_registry.json",
)

BLOCKCHAIN_AUTO_VALIDATE = True


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

LOG_LEVEL = "INFO"

MAIN_LOG_FILE = os.path.join(
    LOG_DIR,
    "main.log",
)

TRAINING_LOG_FILE = os.path.join(
    LOG_DIR,
    "training.log",
)

ENCRYPTION_LOG_FILE = os.path.join(
    LOG_DIR,
    "encryption.log",
)

AGGREGATION_LOG_FILE = os.path.join(
    LOG_DIR,
    "aggregation.log",
)
