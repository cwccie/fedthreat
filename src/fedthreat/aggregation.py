"""Aggregation strategies for federated learning updates."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from fedthreat.models import ClientUpdate, ModelWeights

logger = logging.getLogger(__name__)


def fed_avg(updates: Sequence[ClientUpdate]) -> ModelWeights:
    """Federated Averaging — weighted average of client updates.

    Each client's contribution is weighted by the number of training
    samples it used, ensuring clients with more data have proportionally
    more influence.

    Args:
        updates: Sequence of client updates to aggregate.

    Returns:
        Aggregated model weights.

    Raises:
        ValueError: If no updates are provided or updates have mismatched keys.
    """
    if not updates:
        raise ValueError("Cannot aggregate empty list of updates")

    total_samples = sum(u.num_samples for u in updates)
    if total_samples == 0:
        raise ValueError("Total number of samples across all clients is zero")

    keys = updates[0].weights.keys()
    for u in updates[1:]:
        if set(u.weights.keys()) != set(keys):
            raise ValueError("All client updates must have the same parameter keys")

    aggregated: dict[str, np.ndarray] = {}
    for key in keys:
        weighted_sum = sum(
            u.weights.arrays[key] * (u.num_samples / total_samples)
            for u in updates
        )
        aggregated[key] = weighted_sum  # type: ignore[assignment]

    logger.info(
        "FedAvg: aggregated %d updates (%d total samples)",
        len(updates),
        total_samples,
    )
    return ModelWeights(arrays=aggregated)


def fed_median(updates: Sequence[ClientUpdate]) -> ModelWeights:
    """Coordinate-wise median aggregation.

    More robust to Byzantine (malicious) clients than FedAvg because
    outlier values are suppressed by the median operation.

    Args:
        updates: Sequence of client updates to aggregate.

    Returns:
        Aggregated model weights using coordinate-wise median.

    Raises:
        ValueError: If no updates are provided or updates have mismatched keys.
    """
    if not updates:
        raise ValueError("Cannot aggregate empty list of updates")

    keys = updates[0].weights.keys()
    for u in updates[1:]:
        if set(u.weights.keys()) != set(keys):
            raise ValueError("All client updates must have the same parameter keys")

    aggregated: dict[str, np.ndarray] = {}
    for key in keys:
        stacked = np.stack([u.weights.arrays[key] for u in updates])
        aggregated[key] = np.median(stacked, axis=0)

    logger.info("FedMedian: aggregated %d updates", len(updates))
    return ModelWeights(arrays=aggregated)


def trim_mean(
    updates: Sequence[ClientUpdate],
    trim_ratio: float = 0.1,
) -> ModelWeights:
    """Trimmed mean aggregation.

    Excludes the most extreme values (top and bottom trim_ratio fraction)
    before computing the weighted average. Provides moderate robustness
    against Byzantine clients while retaining better utility than median.

    Args:
        updates: Sequence of client updates to aggregate.
        trim_ratio: Fraction of extreme values to exclude from each end.
            Must be in [0.0, 0.5).

    Returns:
        Aggregated model weights using trimmed mean.

    Raises:
        ValueError: If trim_ratio is invalid or no updates are provided.
    """
    if not updates:
        raise ValueError("Cannot aggregate empty list of updates")
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError(f"trim_ratio must be in [0.0, 0.5), got {trim_ratio}")

    keys = updates[0].weights.keys()
    for u in updates[1:]:
        if set(u.weights.keys()) != set(keys):
            raise ValueError("All client updates must have the same parameter keys")

    n = len(updates)
    k = int(n * trim_ratio)

    aggregated: dict[str, np.ndarray] = {}
    for key in keys:
        stacked = np.stack([u.weights.arrays[key] for u in updates])
        sorted_arr = np.sort(stacked, axis=0)

        if k > 0:
            trimmed = sorted_arr[k:-k]
        else:
            trimmed = sorted_arr

        aggregated[key] = np.mean(trimmed, axis=0)

    logger.info(
        "TrimMean: aggregated %d updates (trimmed %d from each end)",
        len(updates),
        k,
    )
    return ModelWeights(arrays=aggregated)
