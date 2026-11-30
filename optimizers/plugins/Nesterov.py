"""
Teammate Optimizer Plugin: Nesterov Accelerated Gradient (NAG).
Implements Nesterov-style momentum update compatible with BaseOptimizer
and auto-discovered via `discover_teammate_plugins()`.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from config import DEFAULT_LR, DEFAULT_MOMENTUM_BETA
from optimizers.base import BaseOptimizer
from optimizers.implementations import register_optimizer


@register_optimizer("Nesterov")
class NesterovStrategy(BaseOptimizer):
    """Mini-Batch SGD with Nesterov Accelerated Gradient (NAG) momentum."""

    def __init__(
        self,
        lr: float = DEFAULT_LR,
        beta: float = DEFAULT_MOMENTUM_BETA,
        name: str = "Nesterov",
    ) -> None:
        super().__init__(name=name, lr=lr)
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"Nesterov beta must be in [0, 1), got {beta}")
        self.beta = float(beta)
        self.velocity: Dict[str, np.ndarray] = {}

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        lr = np.float32(self.lr)
        beta = np.float32(self.beta)

        for key in params:
            grad = grads[key]
            if key not in self.velocity:
                self.velocity[key] = np.zeros_like(params[key])

            # Update velocity buffer: v_t = beta * v_{t-1} + g_t
            v_next = beta * self.velocity[key] + grad
            self.velocity[key] = v_next

            # Nesterov lookahead-style update: theta_{t+1} = theta_t - lr * (beta * v_t + g_t)
            nesterov_direction = beta * v_next + grad
            params[key] -= lr * nesterov_direction

    def reset(self) -> None:
        self.velocity.clear()

    def get_config(self) -> Dict[str, Any]:
        return {**super().get_config(), "beta": self.beta}