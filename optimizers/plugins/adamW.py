"""
Advanced Optimizer Plugin: AdamW (Adam with decoupled weight decay).
Same moment estimates and bias correction as Adam. The weight decay is applied
directly to the weights (not added to the gradient), and biases are not decayed.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from config import DEFAULT_EPS, DEFAULT_LR
from optimizers.base import BaseOptimizer
from optimizers.implementations import register_optimizer


@register_optimizer("AdamW")
class AdamWStrategy(BaseOptimizer):
    def __init__(
        self,
        lr: float = DEFAULT_LR,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = DEFAULT_EPS,
        weight_decay: float = 0.01,
        name: str = "AdamW",
    ) -> None:
        super().__init__(name=name, lr=lr)
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError(f"AdamW betas must be in [0, 1), got ({beta1}, {beta2})")
        if weight_decay < 0:
            raise ValueError(f"AdamW weight_decay must be >= 0, got {weight_decay}")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self.t: int = 0

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        self.t += 1
        b1 = np.float32(self.beta1)
        b2 = np.float32(self.beta2)
        one_minus_b1 = np.float32(1.0 - self.beta1)
        one_minus_b2 = np.float32(1.0 - self.beta2)
        bias_corr1 = np.float32(1.0 - (self.beta1 ** self.t))
        bias_corr2 = np.float32(1.0 - (self.beta2 ** self.t))
        lr = np.float32(self.lr)
        eps = np.float32(self.eps)
        decay = np.float32(self.lr * self.weight_decay)

        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])

            g = np.asarray(grads[key], dtype=np.float32)
            self.m[key] = b1 * self.m[key] + one_minus_b1 * g
            self.v[key] = b2 * self.v[key] + one_minus_b2 * (g ** 2)

            m_hat = self.m[key] / bias_corr1
            v_hat = self.v[key] / bias_corr2

            if key.startswith("W"):
                params[key] -= decay * params[key]
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def reset(self) -> None:
        self.m.clear()
        self.v.clear()
        self.t = 0

    def get_config(self) -> Dict[str, Any]:
        return {
            **super().get_config(),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
        }