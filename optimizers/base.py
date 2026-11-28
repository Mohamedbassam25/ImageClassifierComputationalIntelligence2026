"""
Phase 4: Abstract Optimizer Strategy Contract.
Enforces a strict interface (`step(params, grads)` and `reset()`) so baseline
and custom teammate optimizers plug into the training loop with zero changes
to model or trainer code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from config import DEFAULT_LR


class BaseOptimizer(ABC):
    """
    Uniform Strategy contract that every optimizer MUST implement.
    The training loop interacts exclusively with this interface.
    """

    def __init__(self, name: str, lr: float = DEFAULT_LR) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("Optimizer name must be a non-empty string.")
        if lr <= 0 or np.isnan(lr) or np.isinf(lr):
            raise ValueError(f"Learning rate must be finite and positive, got {lr}")
        self.name = name
        self.lr = float(lr)

    @abstractmethod
    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        """
        Applies an in-place parameter update using the current mini-batch gradients.
        Implementations MUST update `params[key]` in-place and MUST NOT mutate `grads`.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Clears all internal state buffers (velocity, moments, step counters)."""
        raise NotImplementedError

    def get_config(self) -> Dict[str, Any]:
        """Returns serializable hyperparameters for telemetry logging and auditability."""
        return {"optimizer_name": self.name, "lr": self.lr}

    def __repr__(self) -> str:
        cfg_str = ", ".join(f"{k}={v}" for k, v in self.get_config().items())
        return f"{self.__class__.__name__}({cfg_str})"
