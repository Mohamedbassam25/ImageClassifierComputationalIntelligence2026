"""
Phase 2: Fixed Neural Network Architecture & Checkpoint Serialization.
Implements a deterministic Multi-Layer Perceptron (ReLU hidden layers, Softmax
output, Categorical Cross-Entropy loss) with He/Xavier initialization and
exact weight checkpoint serialization so all optimizers start identically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np

from config import INITIAL_WEIGHTS_PATH, LAYER_DIMS, SEED


class FixedBenchmarkMLP:
    """
    Fixed 3-Layer MLP (784 -> 256 -> 128 -> 10) for optimizer benchmarking.
    Exposes `self.params` and `self.grads` dictionaries so external optimizers
    update weights polymorphically without coupling to model internals.
    """

    def __init__(
        self,
        layer_dims: Tuple[int, ...] = LAYER_DIMS,
        seed: int = SEED,
    ) -> None:
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must specify at least input and output dimensions.")
        self.layer_dims = tuple(layer_dims)
        self.num_layers = len(self.layer_dims) - 1
        self.seed = seed

        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}
        self.cache: Dict[str, np.ndarray] = {}

        self._initialize_weights(seed)

    def _initialize_weights(self, seed: int) -> None:
        """Deterministic He Normal init for ReLU layers and Xavier Normal for Softmax output."""
        rng = np.random.default_rng(seed)
        self.params.clear()
        self.grads.clear()
        self.cache.clear()

        for layer_idx in range(1, self.num_layers + 1):
            n_in = self.layer_dims[layer_idx - 1]
            n_out = self.layer_dims[layer_idx]

            if layer_idx < self.num_layers:
                # He Normal initialization for ReLU hidden layers
                std = np.sqrt(2.0 / n_in)
            else:
                # Xavier/Glorot Normal initialization for Softmax output layer
                std = np.sqrt(1.0 / n_in)

            w_key = f"W{layer_idx}"
            b_key = f"b{layer_idx}"
            self.params[w_key] = rng.normal(0.0, std, size=(n_in, n_out)).astype(np.float32)
            self.params[b_key] = np.zeros((1, n_out), dtype=np.float32)
            self.grads[w_key] = np.zeros_like(self.params[w_key])
            self.grads[b_key] = np.zeros_like(self.params[b_key])

    @staticmethod
    def _relu(Z: np.ndarray) -> np.ndarray:
        return np.maximum(np.float32(0.0), Z)

    @staticmethod
    def _relu_backward(dA: np.ndarray, Z: np.ndarray) -> np.ndarray:
        dZ = np.array(dA, copy=True)
        dZ[Z <= 0.0] = 0.0
        return dZ

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Computes class probability distributions of shape (N, num_classes).
        When `training=False`, skips populating backprop activation caches.
        """
        A = X
        if training:
            self.cache["A0"] = X

        for layer_idx in range(1, self.num_layers):
            Z = A @ self.params[f"W{layer_idx}"] + self.params[f"b{layer_idx}"]
            A = self._relu(Z)
            if training:
                self.cache[f"Z{layer_idx}"] = Z
                self.cache[f"A{layer_idx}"] = A

        L = self.num_layers
        ZL = A @ self.params[f"W{L}"] + self.params[f"b{L}"]
        AL = self._softmax(ZL)
        if training:
            self.cache[f"Z{L}"] = ZL
            self.cache[f"A{L}"] = AL
        return AL

    @staticmethod
    def compute_loss(probs: np.ndarray, y_one_hot: np.ndarray) -> float:
        """Sample-averaged Categorical Cross-Entropy loss."""
        eps = 1e-12
        probs_clipped = np.clip(probs, eps, 1.0 - eps)
        num_samples = y_one_hot.shape[0]
        return float(-np.sum(y_one_hot * np.log(probs_clipped)) / num_samples)

    def backward(self, y_one_hot: np.ndarray) -> None:
        """Computes analytical gradients via backpropagation into `self.grads`."""
        num_samples = y_one_hot.shape[0]
        L = self.num_layers

        # Combined Softmax + Categorical Cross-Entropy gradient: (P - Y) / N
        dZ = ((self.cache[f"A{L}"] - y_one_hot) / num_samples).astype(np.float32)

        for layer_idx in reversed(range(1, L + 1)):
            A_prev = self.cache[f"A{layer_idx - 1}"]
            self.grads[f"W{layer_idx}"] = (A_prev.T @ dZ).astype(np.float32)
            self.grads[f"b{layer_idx}"] = np.sum(dZ, axis=0, keepdims=True).astype(np.float32)

            if layer_idx > 1:
                dA_prev = dZ @ self.params[f"W{layer_idx}"].T
                dZ = self._relu_backward(dA_prev, self.cache[f"Z{layer_idx - 1}"])

    def compute_grad_l2_norm(self) -> float:
        """Computes global L2 norm across all parameter gradients for telemetry."""
        sq_sum = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in self.grads.values())
        return float(np.sqrt(sq_sum))

    def compute_weight_l2_norm(self) -> float:
        """Computes global L2 norm across all parameters (used to verify starting parity)."""
        sq_sum = sum(float(np.sum(p.astype(np.float64) ** 2)) for p in self.params.values())
        return float(np.sqrt(sq_sum))

    def total_parameters(self) -> int:
        """Returns total number of trainable scalar parameters."""
        return sum(int(param.size) for param in self.params.values())

    def save_weights(self, filepath: Union[str, Path]) -> Path:
        """Serializes current model parameters to a `.npz` checkpoint."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(filepath, **{k: v.copy() for k, v in self.params.items()})
        return filepath

    def load_weights(self, filepath: Union[str, Path]) -> None:
        """Restores model parameters from disk and zeroes gradient/activation buffers."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Weight checkpoint not found at {filepath}")

        with np.load(filepath) as loaded:
            for key in self.params:
                if key not in loaded:
                    raise KeyError(f"Checkpoint {filepath} is missing parameter '{key}'")
                if loaded[key].shape != self.params[key].shape:
                    raise ValueError(
                        f"Shape mismatch for '{key}': expected {self.params[key].shape}, "
                        f"got {loaded[key].shape}"
                    )
                self.params[key] = np.array(loaded[key], dtype=np.float32, copy=True)
                self.grads[key].fill(0.0)
        self.cache.clear()

    def save_initial_weights(
        self, filepath: Union[str, Path] = INITIAL_WEIGHTS_PATH
    ) -> Path:
        """Serializes the locked initial weights so every optimizer starts identically."""
        saved = self.save_weights(filepath)
        print(
            f"[Phase 2] Serialized locked initial MLP weights ({self.total_parameters():,} params) "
            f"to: {saved}"
        )
        return saved

    def load_initial_weights(
        self, filepath: Union[str, Path] = INITIAL_WEIGHTS_PATH
    ) -> None:
        """Restores exact locked starting weights before running a new optimizer."""
        self.load_weights(filepath)


def prepare_initial_model_checkpoint(
    filepath: Union[str, Path] = INITIAL_WEIGHTS_PATH,
    layer_dims: Tuple[int, ...] = LAYER_DIMS,
    seed: int = SEED,
    force_reinit: bool = False,
) -> Tuple[FixedBenchmarkMLP, Path]:
    """
    Instantiates the benchmark MLP and guarantees a valid locked initial checkpoint
    exists on disk for exact cross-optimizer parity.
    """
    filepath = Path(filepath)
    model = FixedBenchmarkMLP(layer_dims=layer_dims, seed=seed)

    if not force_reinit and filepath.exists():
        try:
            model.load_initial_weights(filepath)
            print(
                f"[Phase 2] Verified existing locked initial weights at: {filepath} "
                f"(L2 norm: {model.compute_weight_l2_norm():.6f})"
            )
            return model, filepath
        except (KeyError, ValueError):
            print(f"[Phase 2] Existing checkpoint incompatible with {layer_dims}; regenerating.")

    model.save_initial_weights(filepath)
    return model, filepath


if __name__ == "__main__":
    mlp, ckpt = prepare_initial_model_checkpoint(force_reinit=True)
    rng_test = np.random.default_rng(SEED)
    dummy_X = rng_test.standard_normal((8, LAYER_DIMS[0]), dtype=np.float32)
    dummy_y = np.eye(LAYER_DIMS[-1], dtype=np.float32)[np.arange(8)]
    probs = mlp.forward(dummy_X)
    loss = mlp.compute_loss(probs, dummy_y)
    mlp.backward(dummy_y)
    print(
        f"Output shape: {probs.shape} | Row sum: {probs[0].sum():.5f} | "
        f"Initial Loss: {loss:.4f} | Grad L2 Norm: {mlp.compute_grad_l2_norm():.4f}"
    )
