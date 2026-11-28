"""
Global configuration constants and deterministic environment setup for the
Image Classification Optimizer Benchmarking Harness.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

# ==============================================================================
# REPRODUCIBILITY & TRAINING HYPERPARAMETERS
# ==============================================================================
SEED: int = 42
BATCH_SIZE: int = 64
EVAL_BATCH_SIZE: int = 256
NUM_EPOCHS: int = 20

# Identical default learning rate across all optimizers for controlled comparison
DEFAULT_LR: float = 0.001

# Standard secondary algorithm coefficients
DEFAULT_MOMENTUM_BETA: float = 0.9
DEFAULT_RMSPROP_DECAY: float = 0.9
DEFAULT_ADAM_BETA1: float = 0.9
DEFAULT_ADAM_BETA2: float = 0.999
DEFAULT_EPS: float = 1e-8

# Optional per-optimizer hyperparameter overrides (empty -> strict identical LR)
OPTIMIZER_OVERRIDES: Dict[str, Dict[str, Any]] = {}

# ==============================================================================
# DATASET & FIXED ARCHITECTURE CONSTANTS
# ==============================================================================
DATASET_NAME: str = "Fashion-MNIST"
DATASET_VERSION: int = 1
TRAIN_VAL_SPLIT_INDEX: int = 60_000  # Canonical 60k train/val + 10k locked test
VAL_RATIO: float = 0.15              # 51,000 train / 9,000 stratified val
LAYER_DIMS: Tuple[int, ...] = (784, 256, 128, 10)

CLASS_NAMES: Tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

# ==============================================================================
# WORKSPACE PATHS
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "processed_data"
SPLITS_PATH: Path = DATA_DIR / f"{DATASET_NAME.lower()}_splits.npz"

CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
INITIAL_WEIGHTS_PATH: Path = CHECKPOINT_DIR / "initial_mlp_weights.npz"
TRAINED_WEIGHTS_DIR: Path = CHECKPOINT_DIR / "trained"

LOGS_DIR: Path = PROJECT_ROOT / "logs"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
PLOTS_DIR: Path = RESULTS_DIR / "plots"
SUMMARY_CSV_PATH: Path = RESULTS_DIR / "optimizer_comparison.csv"
SUMMARY_MD_PATH: Path = RESULTS_DIR / "optimizer_comparison.md"
SUMMARY_JSON_PATH: Path = RESULTS_DIR / "optimizer_comparison.json"

PLUGINS_DIR: Path = PROJECT_ROOT / "optimizers" / "plugins"


def set_global_determinism(seed: int = SEED) -> None:
    """Locks Python and NumPy global random seeds for strict reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
