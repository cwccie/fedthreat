"""Core data models for federated threat detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ModelWeights:
    """Container for model parameter arrays.

    Attributes:
        arrays: Mapping of parameter names to numpy arrays.
    """

    arrays: Dict[str, np.ndarray] = field(default_factory=dict)

    def copy(self) -> ModelWeights:
        """Return a deep copy of the weights."""
        return ModelWeights(
            arrays={k: v.copy() for k, v in self.arrays.items()}
        )

    def keys(self) -> list[str]:
        """Return parameter names."""
        return list(self.arrays.keys())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelWeights):
            return NotImplemented
        if set(self.arrays.keys()) != set(other.arrays.keys()):
            return False
        return all(
            np.array_equal(self.arrays[k], other.arrays[k])
            for k in self.arrays
        )


@dataclass
class TrainingConfig:
    """Configuration for a single training round.

    Attributes:
        epochs: Number of local training epochs.
        lr: Learning rate.
        batch_size: Mini-batch size for local training.
        dp_epsilon: Differential privacy epsilon (None to disable DP).
        dp_delta: Differential privacy delta.
        dp_max_grad_norm: L2 norm bound for gradient clipping.
    """

    epochs: int = 1
    lr: float = 0.01
    batch_size: int = 32
    dp_epsilon: float | None = None
    dp_delta: float = 1e-5
    dp_max_grad_norm: float = 1.0


@dataclass
class ClientUpdate:
    """Result of local training from a single client.

    Attributes:
        weights: Updated model weights after local training.
        num_samples: Number of training samples used.
        metrics: Optional dictionary of training metrics.
    """

    weights: ModelWeights
    num_samples: int
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GlobalModel:
    """Global model state after aggregation.

    Attributes:
        weights: Aggregated model weights.
        round_num: Current federated learning round number.
        metrics: Optional dictionary of global metrics.
    """

    weights: ModelWeights
    round_num: int
    metrics: Dict[str, Any] = field(default_factory=dict)
