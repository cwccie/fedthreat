"""Differential privacy utilities for federated learning."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from fedthreat.models import ClientUpdate, ModelWeights

logger = logging.getLogger(__name__)


class DPClientWrapper:
    """Wraps client updates with differential privacy guarantees.

    Applies gradient clipping (L2 norm bound) and Gaussian noise calibrated
    to the specified (epsilon, delta) privacy parameters.

    Args:
        max_grad_norm: L2 norm bound for clipping.
        epsilon: Privacy budget per round.
        delta: Failure probability for DP guarantee.
        noise_multiplier: If provided, overrides the noise computed from epsilon/delta.
    """

    def __init__(
        self,
        max_grad_norm: float = 1.0,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        noise_multiplier: float | None = None,
    ) -> None:
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if not (0 < delta < 1):
            raise ValueError("delta must be in (0, 1)")

        self.max_grad_norm = max_grad_norm
        self.epsilon = epsilon
        self.delta = delta

        if noise_multiplier is not None:
            self.noise_multiplier = noise_multiplier
        else:
            # Calibrate noise using the Gaussian mechanism:
            # sigma >= sqrt(2 * ln(1.25 / delta)) * sensitivity / epsilon
            self.noise_multiplier = (
                math.sqrt(2.0 * math.log(1.25 / delta)) * max_grad_norm / epsilon
            )

        logger.info(
            "DPClientWrapper: eps=%.2f, delta=%.1e, clip=%.2f, sigma=%.4f",
            epsilon,
            delta,
            max_grad_norm,
            self.noise_multiplier,
        )

    def _clip_weights(self, weights: ModelWeights, reference: ModelWeights) -> ModelWeights:
        """Clip the update (weights - reference) to L2 norm bound.

        Args:
            weights: Updated model weights after training.
            reference: Original model weights before training.

        Returns:
            Clipped weights such that the update norm <= max_grad_norm.
        """
        # Compute the update delta
        deltas: dict[str, np.ndarray] = {}
        for key in weights.arrays:
            deltas[key] = weights.arrays[key] - reference.arrays[key]

        # Compute global L2 norm of the update
        total_norm_sq = sum(np.sum(d**2) for d in deltas.values())
        total_norm = float(np.sqrt(total_norm_sq))

        # Clip if needed
        clip_factor = min(1.0, self.max_grad_norm / max(total_norm, 1e-10))

        clipped: dict[str, np.ndarray] = {}
        for key in weights.arrays:
            clipped[key] = reference.arrays[key] + deltas[key] * clip_factor

        if clip_factor < 1.0:
            logger.debug(
                "Clipped update: norm %.4f -> %.4f", total_norm, self.max_grad_norm
            )

        return ModelWeights(arrays=clipped)

    def _add_noise(self, weights: ModelWeights, reference: ModelWeights) -> ModelWeights:
        """Add calibrated Gaussian noise to the update.

        Args:
            weights: Clipped model weights.
            reference: Original model weights before training.

        Returns:
            Noised weights providing (epsilon, delta)-DP guarantee.
        """
        noised: dict[str, np.ndarray] = {}
        for key in weights.arrays:
            delta_w = weights.arrays[key] - reference.arrays[key]
            noise = np.random.normal(
                loc=0.0,
                scale=self.noise_multiplier,
                size=delta_w.shape,
            )
            noised[key] = reference.arrays[key] + delta_w + noise

        return ModelWeights(arrays=noised)

    def apply(
        self,
        update: ClientUpdate,
        reference_weights: ModelWeights,
    ) -> ClientUpdate:
        """Apply DP mechanisms to a client update.

        Args:
            update: Raw client update from local training.
            reference_weights: Global model weights before this round's training.

        Returns:
            New ClientUpdate with clipped and noised weights.
        """
        clipped = self._clip_weights(update.weights, reference_weights)
        noised = self._add_noise(clipped, reference_weights)

        metrics = dict(update.metrics)
        metrics["dp_applied"] = True
        metrics["dp_epsilon"] = self.epsilon
        metrics["dp_delta"] = self.delta

        return ClientUpdate(
            weights=noised,
            num_samples=update.num_samples,
            metrics=metrics,
        )


@dataclass
class PrivacyAccountant:
    """Track cumulative privacy budget using simple composition.

    Uses basic sequential composition: after k rounds with per-round
    epsilon_i, the total privacy cost is sum(epsilon_i). Advanced
    composition (e.g., moments accountant) can be added in subclasses.

    Attributes:
        total_epsilon: Cumulative epsilon spent.
        total_delta: Cumulative delta spent.
        rounds: List of (epsilon, delta) pairs for each round.
        budget_epsilon: Maximum allowed total epsilon (None for unlimited).
        budget_delta: Maximum allowed total delta (None for unlimited).
    """

    total_epsilon: float = 0.0
    total_delta: float = 0.0
    rounds: list[tuple[float, float]] = field(default_factory=list)
    budget_epsilon: float | None = None
    budget_delta: float | None = None

    def record_round(self, epsilon: float, delta: float) -> None:
        """Record privacy spent in one round.

        Args:
            epsilon: Epsilon spent this round.
            delta: Delta spent this round.

        Raises:
            ValueError: If recording would exceed the budget.
        """
        new_eps = self.total_epsilon + epsilon
        new_delta = self.total_delta + delta

        if self.budget_epsilon is not None and new_eps > self.budget_epsilon:
            raise ValueError(
                f"Privacy budget exceeded: {new_eps:.4f} > {self.budget_epsilon:.4f}"
            )
        if self.budget_delta is not None and new_delta > self.budget_delta:
            raise ValueError(
                f"Delta budget exceeded: {new_delta:.6f} > {self.budget_delta:.6f}"
            )

        self.total_epsilon = new_eps
        self.total_delta = new_delta
        self.rounds.append((epsilon, delta))

        logger.info(
            "Privacy accountant: round %d, eps=%.4f (total=%.4f), delta=%.1e (total=%.1e)",
            len(self.rounds),
            epsilon,
            self.total_epsilon,
            delta,
            self.total_delta,
        )

    def remaining_epsilon(self) -> float | None:
        """Return remaining epsilon budget, or None if unlimited."""
        if self.budget_epsilon is None:
            return None
        return self.budget_epsilon - self.total_epsilon

    def remaining_delta(self) -> float | None:
        """Return remaining delta budget, or None if unlimited."""
        if self.budget_delta is None:
            return None
        return self.budget_delta - self.total_delta

    @property
    def num_rounds(self) -> int:
        """Number of rounds recorded."""
        return len(self.rounds)
