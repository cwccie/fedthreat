"""Federated learning utilities for distributed threat detection."""

from fedthreat.models import (
    ClientUpdate,
    GlobalModel,
    ModelWeights,
    TrainingConfig,
)

__version__ = "0.1.0"

__all__ = [
    "ClientUpdate",
    "GlobalModel",
    "ModelWeights",
    "TrainingConfig",
    "__version__",
]
