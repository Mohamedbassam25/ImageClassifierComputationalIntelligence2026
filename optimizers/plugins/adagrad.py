"""
Teammate Optimizer Plugin: Adaptive Gradient Algorithm (AdaGrad).
Implements AdaGrad parameter updates compatible with BaseOptimizer
and auto-discovered via `discover_teammate_plugins()`.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from config import DEFAULT_EPS, DEFAULT_LR
from optimizers.base import BaseOptimizer
from optimizers.implementations import register_optimizer


@register_optimizer("AdaGrad")
class AdaGradStrategy(BaseOptimizer):
    """Adaptive Gradient Algorithm (Duchi et al.) with per-parameter squared gradient accumulation."""

    def __init__(
        self,
        lr: float = DEFAULT_LR,
        eps: float = DEFAULT_EPS,
        name: str = "AdaGrad",
    ) -> None:
        super().__init__(name=name, lr=lr)
        if eps <= 0 or np.isnan(eps) or np.isinf(eps):
            raise ValueError(f"AdaGrad eps must be finite and positive, got {eps}")
        self.eps = float(eps)
        self.sq_grads: Dict[str, np.ndarray] = {}

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        lr = np.float32(self.lr)
        eps = np.float32(self.eps)

        for key in params:
            grad = np.asarray(grads[key], dtype=np.float32)
            if key not in self.sq_grads:
                self.sq_grads[key] = np.zeros_like(params[key])

            self.sq_grads[key] += grad * grad
            params[key] -= lr * grad / (np.sqrt(self.sq_grads[key]) + eps)

    def reset(self) -> None:
        self.sq_grads.clear()

    def get_config(self) -> Dict[str, Any]:
        return {**super().get_config(), "eps": self.eps}
