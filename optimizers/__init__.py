"""
Optimizer Strategy Package.
Exposes BaseOptimizer, concrete reference implementations, and the plugin
registration utilities for teammate extensions.
"""

from optimizers.base import BaseOptimizer
from optimizers.implementations import (
    OPTIMIZER_REGISTRY,
    AdamStrategy,
    MomentumStrategy,
    RMSpropStrategy,
    SGDStrategy,
    build_optimizer_suite,
    discover_teammate_plugins,
    register_optimizer,
    register_optimizer_class,
)

__all__ = [
    "BaseOptimizer",
    "SGDStrategy",
    "MomentumStrategy",
    "RMSpropStrategy",
    "AdamStrategy",
    "OPTIMIZER_REGISTRY",
    "register_optimizer",
    "register_optimizer_class",
    "discover_teammate_plugins",
    "build_optimizer_suite",
]
