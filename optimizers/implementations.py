"""
Phase 4: Concrete Optimizer Strategies & Extensible Teammate Plugin Registry.
Includes reference NumPy implementations for SGD, Classical Momentum, RMSprop,
and Adam, plus a decorator/plugin discovery hook so custom teammate variants
automatically join the identical benchmark harness.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Type, Union

import numpy as np

from config import (
    DEFAULT_ADAM_BETA1,
    DEFAULT_ADAM_BETA2,
    DEFAULT_EPS,
    DEFAULT_LR,
    DEFAULT_MOMENTUM_BETA,
    DEFAULT_RMSPROP_DECAY,
    OPTIMIZER_OVERRIDES,
    PLUGINS_DIR,
)
from optimizers.base import BaseOptimizer

OptimizerFactory = Union[Type[BaseOptimizer], Callable[..., BaseOptimizer]]

# Global registry mapping canonical optimizer names to their class/factory
OPTIMIZER_REGISTRY: Dict[str, OptimizerFactory] = {}


def register_optimizer(name: str) -> Callable[[OptimizerFactory], OptimizerFactory]:
    """
    Decorator for registering a baseline or custom teammate optimizer in the
    benchmark suite.

    Example (for teammates):
        @register_optimizer("Nesterov")
        class NesterovStrategy(BaseOptimizer):
            ...
    """
    if not name or not isinstance(name, str):
        raise ValueError("Registered optimizer name must be a non-empty string.")

    def _decorator(cls_or_factory: OptimizerFactory) -> OptimizerFactory:
        if isinstance(cls_or_factory, type) and not issubclass(cls_or_factory, BaseOptimizer):
            raise TypeError(
                f"Registered class '{cls_or_factory.__name__}' must inherit from BaseOptimizer."
            )
        OPTIMIZER_REGISTRY[name] = cls_or_factory
        return cls_or_factory

    return _decorator


def register_optimizer_class(name: str, cls_or_factory: OptimizerFactory) -> None:
    """Imperative registration helper for external scripts or teammate notebooks."""
    register_optimizer(name)(cls_or_factory)


def discover_teammate_plugins(plugins_dir: Union[str, Path] = PLUGINS_DIR) -> List[str]:
    """
    Dynamically imports any `*.py` files placed inside `optimizers/plugins/`
    (ignoring files prefixed with `_`), allowing teammates to add custom
    `@register_optimizer(...)` implementations without editing core files.
    """
    plugins_path = Path(plugins_dir)
    if not plugins_path.exists():
        return []

    before = set(OPTIMIZER_REGISTRY.keys())
    for py_file in sorted(plugins_path.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        module_name = f"optimizers.plugins.{py_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, py_file)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    added = [k for k in OPTIMIZER_REGISTRY.keys() if k not in before]
    if added:
        print(f"[Phase 4] Discovered teammate optimizer plugins: {added}")
    return added


# ==============================================================================
# CONCRETE BASELINE STRATEGIES
# ==============================================================================
@register_optimizer("SGD")
class SGDStrategy(BaseOptimizer):
    """Vanilla Mini-Batch Stochastic Gradient Descent."""

    def __init__(self, lr: float = DEFAULT_LR, name: str = "SGD") -> None:
        super().__init__(name=name, lr=lr)

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        lr = np.float32(self.lr)
        for key in params:
            params[key] -= lr * grads[key]

    def reset(self) -> None:
        pass  # Stateless optimizer


@register_optimizer("Momentum")
class MomentumStrategy(BaseOptimizer):
    """Mini-Batch SGD with Classical Polyak Momentum."""

    def __init__(
        self,
        lr: float = DEFAULT_LR,
        beta: float = DEFAULT_MOMENTUM_BETA,
        name: str = "Momentum",
    ) -> None:
        super().__init__(name=name, lr=lr)
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"Momentum beta must be in [0, 1), got {beta}")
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
            if key not in self.velocity:
                self.velocity[key] = np.zeros_like(params[key])
            self.velocity[key] = beta * self.velocity[key] + grads[key]
            params[key] -= lr * self.velocity[key]

    def reset(self) -> None:
        self.velocity.clear()

    def get_config(self) -> Dict[str, Any]:
        return {**super().get_config(), "beta": self.beta}


@register_optimizer("RMSprop")
class RMSpropStrategy(BaseOptimizer):
    """Root Mean Square Propagation (Hinton)."""

    def __init__(
        self,
        lr: float = DEFAULT_LR,
        decay_rate: float = DEFAULT_RMSPROP_DECAY,
        eps: float = DEFAULT_EPS,
        name: str = "RMSprop",
    ) -> None:
        super().__init__(name=name, lr=lr)
        if not (0.0 <= decay_rate < 1.0):
            raise ValueError(f"RMSprop decay_rate must be in [0, 1), got {decay_rate}")
        if eps <= 0 or np.isnan(eps) or np.isinf(eps):
            raise ValueError(f"RMSprop eps must be finite and positive, got {eps}")
        self.decay_rate = float(decay_rate)
        self.eps = float(eps)
        self.sq_grads: Dict[str, np.ndarray] = {}

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        lr = np.float32(self.lr)
        rho = np.float32(self.decay_rate)
        one_minus_rho = np.float32(1.0 - self.decay_rate)
        eps = np.float32(self.eps)

        for key in params:
            if key not in self.sq_grads:
                self.sq_grads[key] = np.zeros_like(params[key])
            self.sq_grads[key] = rho * self.sq_grads[key] + one_minus_rho * (grads[key] ** 2)
            params[key] -= lr * grads[key] / (np.sqrt(self.sq_grads[key]) + eps)

    def reset(self) -> None:
        self.sq_grads.clear()

    def get_config(self) -> Dict[str, Any]:
        return {
            **super().get_config(),
            "decay_rate": self.decay_rate,
            "eps": self.eps,
        }


@register_optimizer("Adam")
class AdamStrategy(BaseOptimizer):
    """Adaptive Moment Estimation (Adam) with first- and second-moment bias correction."""

    def __init__(
        self,
        lr: float = DEFAULT_LR,
        beta1: float = DEFAULT_ADAM_BETA1,
        beta2: float = DEFAULT_ADAM_BETA2,
        eps: float = DEFAULT_EPS,
        name: str = "Adam",
    ) -> None:
        super().__init__(name=name, lr=lr)
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError(f"Adam betas must be in [0, 1), got ({beta1}, {beta2})")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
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

        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])

            self.m[key] = b1 * self.m[key] + one_minus_b1 * grads[key]
            self.v[key] = b2 * self.v[key] + one_minus_b2 * (grads[key] ** 2)

            m_hat = self.m[key] / bias_corr1
            v_hat = self.v[key] / bias_corr2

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
        }


def build_optimizer_suite(
    lr: float = DEFAULT_LR,
    overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    include: Optional[Iterable[str]] = None,
    plugins_dir: Union[str, Path] = PLUGINS_DIR,
) -> Dict[str, BaseOptimizer]:
    """
    Instantiates all registered optimizers under an identical base learning rate
    (plus any explicit per-optimizer overrides when requested).
    """
    discover_teammate_plugins(plugins_dir=plugins_dir)

    merged_overrides: Dict[str, Dict[str, Any]] = {
        k: dict(v) for k, v in OPTIMIZER_OVERRIDES.items()
    }
    if overrides:
        for k, v in overrides.items():
            merged_overrides.setdefault(k, {}).update(v)

    selected_names = list(OPTIMIZER_REGISTRY.keys()) if include is None else list(include)
    suite: Dict[str, BaseOptimizer] = {}

    for opt_name in selected_names:
        if opt_name not in OPTIMIZER_REGISTRY:
            available = ", ".join(OPTIMIZER_REGISTRY.keys())
            raise KeyError(
                f"Unknown optimizer '{opt_name}'. Registered optimizers: [{available}]"
            )
        kwargs: Dict[str, Any] = {"lr": lr}
        if opt_name in merged_overrides:
            kwargs.update(merged_overrides[opt_name])
        instance = OPTIMIZER_REGISTRY[opt_name](**kwargs)
        if not isinstance(instance, BaseOptimizer):
            raise TypeError(
                f"Factory for '{opt_name}' returned {type(instance).__name__}, "
                "expected BaseOptimizer."
            )
        suite[opt_name] = instance

    return suite
