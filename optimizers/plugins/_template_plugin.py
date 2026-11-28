"""
Example template for custom teammate optimizers.
Files prefixed with `_` are ignored by auto-discovery; copy this file to e.g.
`optimizers/plugins/nesterov.py` (without leading underscore) and run `python main.py`
to benchmark your optimizer automatically alongside SGD, Momentum, RMSprop, and Adam!
"""

from typing import Any, Dict
import numpy as np

from config import DEFAULT_LR
from optimizers.base import BaseOptimizer
from optimizers.implementations import register_optimizer


@register_optimizer("ExampleTeammateOpt")
class ExampleTeammateStrategy(BaseOptimizer):
    def __init__(self, lr: float = DEFAULT_LR, beta: float = 0.9) -> None:
        super().__init__(name="ExampleTeammateOpt", lr=lr)
        self.beta = float(beta)
        self.buf: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        for key in params:
            if key not in self.buf:
                self.buf[key] = np.zeros_like(params[key])
            # Nesterov lookahead update example
            prev_buf = self.buf[key].copy()
            self.buf[key] = np.float32(self.beta) * self.buf[key] - np.float32(self.lr) * grads[key]
            params[key] += -np.float32(self.beta) * prev_buf + np.float32(1.0 + self.beta) * self.buf[key]

    def reset(self) -> None:
        self.buf.clear()

    def get_config(self) -> Dict[str, Any]:
        return {**super().get_config(), "beta": self.beta}
