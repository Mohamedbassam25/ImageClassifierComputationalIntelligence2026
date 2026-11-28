"""
Phase 1: Deterministic Data Pipeline.
Handles dataset acquisition, integrity sanity checks, leakage-free zero-mean /
unit-variance standardization, stratified train/validation splitting, one-hot
encoding, and compressed disk serialization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from config import (
    DATA_DIR,
    DATASET_NAME,
    DATASET_VERSION,
    LAYER_DIMS,
    SEED,
    SPLITS_PATH,
    TRAIN_VAL_SPLIT_INDEX,
    VAL_RATIO,
)

DatasetSplit = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _validate_cached_splits(filepath: Path, expected_seed: int) -> bool:
    """Verifies that an existing serialized split archive is complete and matches seed."""
    required_keys = {
        "X_train",
        "y_train",
        "y_train_idx",
        "X_val",
        "y_val",
        "y_val_idx",
        "X_test",
        "y_test",
        "y_test_idx",
        "seed",
    }
    try:
        with np.load(filepath) as archive:
            if not required_keys.issubset(set(archive.files)):
                return False
            cached_seed = int(np.asarray(archive["seed"]).item())
            if cached_seed != expected_seed:
                return False
            if archive["X_train"].shape[1] != LAYER_DIMS[0]:
                return False
        return True
    except Exception:
        return False


def prepare_and_save_dataset(
    dataset_name: str = DATASET_NAME,
    output_dir: Union[str, Path] = DATA_DIR,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
    force_rebuild: bool = False,
) -> Path:
    """
    Downloads, validates, standardizes, stratifies, and serializes the dataset
    so every optimizer run consumes identical train/val/test partitions.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{dataset_name.lower()}_splits.npz"

    if not force_rebuild and save_path.exists() and _validate_cached_splits(save_path, seed):
        print(f"[Phase 1] Verified existing locked dataset splits at: {save_path}")
        return save_path

    # 1. DOWNLOAD & LOAD RAW DATA
    # Use parser="liac-arff" to avoid the pandas 3.x categorical integer bug in sklearn's auto parser
    print(f"[Phase 1] Loading {dataset_name} (v{DATASET_VERSION}) via OpenML...")
    X, y = fetch_openml(
        dataset_name,
        version=DATASET_VERSION,
        return_X_y=True,
        as_frame=False,
        parser="liac-arff",
    )
    y = y.astype(np.int64)

    # 2. RAW DATA SANITY CHECKS
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("Dataset contains NaN or Inf pixel values!")
    if np.isnan(y).any():
        raise ValueError("Dataset contains NaN class labels!")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Sample count mismatch: X={X.shape[0]} vs y={y.shape[0]}")
    if X.shape[1] != LAYER_DIMS[0]:
        raise ValueError(f"Expected {LAYER_DIMS[0]} input features, got {X.shape[1]}")

    unique_classes, class_counts = np.unique(y, return_counts=True)
    num_classes = len(unique_classes)
    if num_classes != LAYER_DIMS[-1]:
        raise ValueError(f"Expected {LAYER_DIMS[-1]} classes, found {num_classes}")

    print(f"  Raw Shape: {X.shape} | Dtype: {X.dtype} | Pixel Range: [{X.min()}, {X.max()}]")
    print(f"  Class Distribution: {dict(zip(unique_classes.tolist(), class_counts.tolist()))}")

    # 3. CANONICAL TRAIN+VAL vs. LOCKED TEST PARTITION
    X = X.astype(np.float32) / 255.0
    X_train_full, X_test = X[:TRAIN_VAL_SPLIT_INDEX], X[TRAIN_VAL_SPLIT_INDEX:]
    y_train_full, y_test = y[:TRAIN_VAL_SPLIT_INDEX], y[TRAIN_VAL_SPLIT_INDEX:]

    # 4. DETERMINISTIC STRATIFIED TRAIN / VALIDATION SPLIT
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_ratio,
        random_state=seed,
        stratify=y_train_full,
    )

    # 5. ZERO-MEAN, UNIT-VARIANCE SCALING (FIT STRICTLY ON TRAIN SET — NO LEAKAGE)
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + np.float32(1e-8)

    X_train = ((X_train - mean) / std).astype(np.float32)
    X_val = ((X_val - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    # Post-scaling sanity check
    for split_name, arr in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"Post-scaling {split_name} contains NaN or Inf values!")

    # One-hot encode labels for Categorical Cross-Entropy: shape (N, num_classes)
    eye = np.eye(num_classes, dtype=np.float32)
    y_train_oh = eye[y_train]
    y_val_oh = eye[y_val]
    y_test_oh = eye[y_test]

    # 6. SERIALIZE LOCKED PARTITIONS TO DISK
    np.savez_compressed(
        save_path,
        X_train=X_train,
        y_train=y_train_oh,
        y_train_idx=y_train,
        X_val=X_val,
        y_val=y_val_oh,
        y_val_idx=y_val,
        X_test=X_test,
        y_test=y_test_oh,
        y_test_idx=y_test,
        mean=mean,
        std=std,
        seed=np.int64(seed),
    )

    print(f"[Phase 1] Saved locked splits to: {save_path}")
    print(
        f"  Train: {X_train.shape} | Val: {X_val.shape} | Locked Test: {X_test.shape} | "
        f"Train Mean: {float(X_train.mean()):.4f} | Train Std: {float(X_train.std()):.4f}"
    )
    return save_path


def load_locked_dataset(
    filepath: Union[str, Path] = SPLITS_PATH,
) -> Dict[str, DatasetSplit]:
    """Loads the serialized train, validation, and locked test splits from disk."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Locked dataset splits not found at {filepath}. Run prepare_and_save_dataset() first."
        )

    with np.load(filepath) as data:
        return {
            "train": (
                np.array(data["X_train"], dtype=np.float32, copy=True),
                np.array(data["y_train"], dtype=np.float32, copy=True),
                np.array(data["y_train_idx"], dtype=np.int64, copy=True),
            ),
            "val": (
                np.array(data["X_val"], dtype=np.float32, copy=True),
                np.array(data["y_val"], dtype=np.float32, copy=True),
                np.array(data["y_val_idx"], dtype=np.int64, copy=True),
            ),
            "test": (
                np.array(data["X_test"], dtype=np.float32, copy=True),
                np.array(data["y_test"], dtype=np.float32, copy=True),
                np.array(data["y_test_idx"], dtype=np.int64, copy=True),
            ),
        }


if __name__ == "__main__":
    prepare_and_save_dataset()
