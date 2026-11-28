"""
Phases 3 & 4: Decoupled Training Engine, Inference-Mode Validation, and
Schema-Enforced Telemetry Logger.
Guarantees every optimizer starts from identical locked weights, processes
identical mini-batch sequences per epoch, and emits strictly validated CSV/JSON
telemetry logs plus trained checkpoints for Phase 5 evaluation.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from config import (
    BATCH_SIZE,
    EVAL_BATCH_SIZE,
    INITIAL_WEIGHTS_PATH,
    LOGS_DIR,
    NUM_EPOCHS,
    SEED,
    TRAINED_WEIGHTS_DIR,
)
from model import FixedBenchmarkMLP
from optimizers.base import BaseOptimizer


def evaluate_model(
    model: FixedBenchmarkMLP,
    X: np.ndarray,
    y_one_hot: np.ndarray,
    batch_size: int = EVAL_BATCH_SIZE,
) -> Tuple[float, float]:
    """
    Evaluates Categorical Cross-Entropy loss and classification accuracy in
    pure inference mode (`training=False`, no backpropagation or cache mutation).
    """
    num_samples = X.shape[0]
    total_loss = 0.0
    total_correct = 0
    y_true_idx = np.argmax(y_one_hot, axis=1)

    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        X_batch = X[start:end]
        y_batch_oh = y_one_hot[start:end]
        y_batch_idx = y_true_idx[start:end]

        probs = model.forward(X_batch, training=False)
        batch_loss = model.compute_loss(probs, y_batch_oh)

        total_loss += batch_loss * (end - start)
        preds = np.argmax(probs, axis=1)
        total_correct += int(np.sum(preds == y_batch_idx))

    return float(total_loss / num_samples), float(total_correct / num_samples)


class ExperimentLogger:
    """
    Schema-enforced structured telemetry logger.
    Guarantees every optimizer run outputs identical CSV and JSON schemas so
    Phase 5 aggregation and plotting require zero manual cleaning.
    """

    SCHEMA_FIELDS: Tuple[str, ...] = (
        "run_id",
        "optimizer",
        "lr",
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "grad_norm",
        "epoch_time_sec",
        "cumulative_time_sec",
    )

    def __init__(self, log_dir: Union[str, Path] = LOGS_DIR) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, Any]] = []
        self._cumulative_time: float = 0.0

    def start_run(self) -> None:
        self.records.clear()
        self._cumulative_time = 0.0

    @classmethod
    def _validate_row(cls, row: Dict[str, Any]) -> None:
        if tuple(row.keys()) != cls.SCHEMA_FIELDS:
            raise ValueError(
                f"Telemetry schema mismatch: got {tuple(row.keys())}, "
                f"expected {cls.SCHEMA_FIELDS}"
            )
        for numeric_key in (
            "lr",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "grad_norm",
            "epoch_time_sec",
            "cumulative_time_sec",
        ):
            val = float(row[numeric_key])
            if np.isnan(val) or np.isinf(val):
                raise FloatingPointError(
                    f"Non-finite telemetry value detected in '{numeric_key}': {val} "
                    f"(run_id={row['run_id']}, epoch={row['epoch']})"
                )

    def log_epoch(
        self,
        run_id: str,
        optimizer: BaseOptimizer,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        grad_norm: float,
        epoch_time_sec: float,
    ) -> Dict[str, Any]:
        self._cumulative_time += float(epoch_time_sec)
        row: Dict[str, Any] = {
            "run_id": str(run_id),
            "optimizer": str(optimizer.name),
            "lr": float(optimizer.lr),
            "epoch": int(epoch),
            "train_loss": round(float(train_loss), 6),
            "train_acc": round(float(train_acc), 6),
            "val_loss": round(float(val_loss), 6),
            "val_acc": round(float(val_acc), 6),
            "grad_norm": round(float(grad_norm), 6),
            "epoch_time_sec": round(float(epoch_time_sec), 4),
            "cumulative_time_sec": round(float(self._cumulative_time), 4),
        }
        self._validate_row(row)
        self.records.append(row)
        return row

    def export(
        self,
        run_id: str,
        optimizer: BaseOptimizer,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Path, Path]:
        csv_path = self.log_dir / f"{run_id}.csv"
        json_path = self.log_dir / f"{run_id}.json"

        with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=list(self.SCHEMA_FIELDS))
            writer.writeheader()
            writer.writerows(self.records)

        best_record = max(self.records, key=lambda r: (r["val_acc"], -r["val_loss"]))
        payload: Dict[str, Any] = {
            "run_id": run_id,
            "optimizer": optimizer.name,
            "hyperparameters": optimizer.get_config(),
            "metadata": metadata or {},
            "best_val_epoch": best_record["epoch"],
            "best_val_acc": best_record["val_acc"],
            "best_val_loss": best_record["val_loss"],
            "total_time_sec": round(self._cumulative_time, 4),
            "history": list(self.records),
        }
        with open(json_path, "w", encoding="utf-8") as f_json:
            json.dump(payload, f_json, indent=2)

        return csv_path, json_path


class BenchmarkHarness:
    """
    Decoupled benchmark runner executing identical training loops across any
    number of `BaseOptimizer` strategies.
    """

    def __init__(
        self,
        model: FixedBenchmarkMLP,
        train_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
        val_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
        initial_weights_path: Union[str, Path] = INITIAL_WEIGHTS_PATH,
        eval_fn: Callable[..., Tuple[float, float]] = evaluate_model,
        batch_size: int = BATCH_SIZE,
        num_epochs: int = NUM_EPOCHS,
        seed: int = SEED,
        log_dir: Union[str, Path] = LOGS_DIR,
        trained_weights_dir: Union[str, Path] = TRAINED_WEIGHTS_DIR,
    ) -> None:
        self.model = model
        self.train_data = train_data
        self.val_data = val_data
        self.initial_weights_path = Path(initial_weights_path)
        self.eval_fn = eval_fn
        self.batch_size = int(batch_size)
        self.num_epochs = int(num_epochs)
        self.seed = int(seed)
        self.logger = ExperimentLogger(log_dir=log_dir)
        self.trained_weights_dir = Path(trained_weights_dir)
        self.trained_weights_dir.mkdir(parents=True, exist_ok=True)
        self._reference_weight_norm: Optional[float] = None

    @staticmethod
    def _validate_strategy(optimizer: BaseOptimizer) -> None:
        if not isinstance(optimizer, BaseOptimizer):
            raise TypeError(
                f"Optimizer '{type(optimizer).__name__}' must inherit from BaseOptimizer."
            )

    def run(self, run_id: str, optimizer: BaseOptimizer) -> Dict[str, Any]:
        """
        Runs a full deterministic training experiment for one optimizer and saves:
          1. Structured CSV & JSON telemetry logs (`logs/{run_id}.csv`, `.json`)
          2. Final & best-validation weight checkpoints (`checkpoints/trained/`)
        """
        self._validate_strategy(optimizer)

        # 1. Restore exact starting weights & clear optimizer state
        self.model.load_initial_weights(self.initial_weights_path)
        optimizer.reset()
        self.logger.start_run()

        init_norm = self.model.compute_weight_l2_norm()
        if self._reference_weight_norm is None:
            self._reference_weight_norm = init_norm
        elif not np.isclose(init_norm, self._reference_weight_norm, rtol=0.0, atol=1e-6):
            raise RuntimeError(
                f"Initial weight parity check failed for {run_id}: "
                f"{init_norm} != {self._reference_weight_norm}"
            )

        X_train, y_train_oh, y_train_idx = self.train_data
        X_val, y_val_oh, _ = self.val_data
        num_train = X_train.shape[0]

        # 2. Seeded RNG guarantees identical mini-batch shuffles at every epoch across all optimizers
        rng = np.random.default_rng(self.seed)

        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_val_epoch = 0
        best_ckpt_path = self.trained_weights_dir / f"{run_id}_best.npz"
        final_ckpt_path = self.trained_weights_dir / f"{run_id}_final.npz"

        print(
            f"\n[Phase 3/4] === Benchmarking [{run_id}] | {optimizer.get_config()} | "
            f"Init Weight L2: {init_norm:.4f} ==="
        )

        for epoch in range(1, self.num_epochs + 1):
            t0 = time.perf_counter()

            perm = rng.permutation(num_train)
            X_shuf = X_train[perm]
            y_oh_shuf = y_train_oh[perm]
            y_idx_shuf = y_train_idx[perm]

            running_loss = 0.0
            running_correct = 0
            running_grad_norm = 0.0
            num_batches = 0

            for start in range(0, num_train, self.batch_size):
                end = min(start + self.batch_size, num_train)
                bs = end - start

                probs = self.model.forward(X_shuf[start:end], training=True)
                loss = self.model.compute_loss(probs, y_oh_shuf[start:end])
                self.model.backward(y_oh_shuf[start:end])

                running_grad_norm += self.model.compute_grad_l2_norm()
                num_batches += 1

                # Polymorphic Strategy call — completely decoupled from update math
                optimizer.step(self.model.params, self.model.grads)

                running_loss += loss * bs
                preds = np.argmax(probs, axis=1)
                running_correct += int(np.sum(preds == y_idx_shuf[start:end]))

            train_loss = running_loss / num_train
            train_acc = running_correct / num_train
            mean_grad_norm = running_grad_norm / max(num_batches, 1)

            # End-of-epoch inference-mode validation
            val_loss, val_acc = self.eval_fn(self.model, X_val, y_val_oh)
            elapsed = time.perf_counter() - t0

            if (val_acc > best_val_acc) or (
                np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss
            ):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_val_epoch = epoch
                self.model.save_weights(best_ckpt_path)

            record = self.logger.log_epoch(
                run_id=run_id,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                grad_norm=mean_grad_norm,
                epoch_time_sec=elapsed,
            )

            print(
                f"  Epoch {epoch:02d}/{self.num_epochs:02d} [{record['epoch_time_sec']:.2f}s] | "
                f"Train Loss: {record['train_loss']:.4f} | Train Acc: {record['train_acc']*100:6.2f}% | "
                f"Val Loss: {record['val_loss']:.4f} | Val Acc: {record['val_acc']*100:6.2f}%"
            )

        self.model.save_weights(final_ckpt_path)
        csv_path, json_path = self.logger.export(
            run_id=run_id,
            optimizer=optimizer,
            metadata={
                "seed": self.seed,
                "batch_size": self.batch_size,
                "num_epochs": self.num_epochs,
                "initial_weight_l2_norm": round(init_norm, 6),
                "best_checkpoint": str(best_ckpt_path),
                "final_checkpoint": str(final_ckpt_path),
            },
        )

        return {
            "run_id": run_id,
            "optimizer": optimizer,
            "history": list(self.logger.records),
            "best_val_epoch": best_val_epoch,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "best_checkpoint": best_ckpt_path,
            "final_checkpoint": final_ckpt_path,
            "csv_path": csv_path,
            "json_path": json_path,
        }
