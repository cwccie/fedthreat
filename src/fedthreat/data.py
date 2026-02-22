"""Data partitioning utilities for federated learning simulation."""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


class DataPartitioner:
    """Partition a dataset into federated client splits.

    Simulates different data distribution scenarios across organizations:
    - IID: Each client gets a random uniform sample.
    - Non-IID (Dirichlet): Clients have different label distributions.
    - Quantity skew: Clients have different dataset sizes.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y: Label array of shape (n_samples,).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seed: int = 42,
    ) -> None:
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")
        self.X = X
        self.y = y
        self.rng = np.random.RandomState(seed)

    def iid_partition(
        self,
        n_clients: int,
    ) -> list[Tuple[np.ndarray, np.ndarray]]:
        """Split data into IID partitions.

        Each client receives a random, roughly equal subset of the data.

        Args:
            n_clients: Number of clients to partition for.

        Returns:
            List of (X_client, y_client) tuples.

        Raises:
            ValueError: If n_clients is invalid.
        """
        if n_clients <= 0:
            raise ValueError("n_clients must be positive")
        if n_clients > len(self.X):
            raise ValueError("n_clients cannot exceed number of samples")

        indices = self.rng.permutation(len(self.X))
        splits = np.array_split(indices, n_clients)

        partitions = [(self.X[s], self.y[s]) for s in splits]

        logger.info(
            "IID partition: %d clients, sizes=%s",
            n_clients,
            [len(s) for s in splits],
        )
        return partitions

    def non_iid_partition(
        self,
        n_clients: int,
        alpha: float = 0.5,
    ) -> list[Tuple[np.ndarray, np.ndarray]]:
        """Split data using Dirichlet distribution for non-IID simulation.

        Lower alpha values create more heterogeneous distributions across
        clients. Alpha -> infinity recovers IID.

        Args:
            n_clients: Number of clients.
            alpha: Dirichlet concentration parameter. Lower = more non-IID.

        Returns:
            List of (X_client, y_client) tuples.

        Raises:
            ValueError: If parameters are invalid.
        """
        if n_clients <= 0:
            raise ValueError("n_clients must be positive")
        if alpha <= 0:
            raise ValueError("alpha must be positive")

        unique_labels = np.unique(self.y)
        client_indices: list[list[int]] = [[] for _ in range(n_clients)]

        for label in unique_labels:
            label_indices = np.where(self.y == label)[0]
            self.rng.shuffle(label_indices)

            # Dirichlet distribution over clients
            proportions = self.rng.dirichlet([alpha] * n_clients)

            # Convert proportions to actual sample counts
            proportions = proportions / proportions.sum()
            counts = (proportions * len(label_indices)).astype(int)

            # Distribute remainder to random clients
            remainder = len(label_indices) - counts.sum()
            for i in range(remainder):
                counts[i % n_clients] += 1

            # Assign indices
            start = 0
            for i in range(n_clients):
                end = start + counts[i]
                client_indices[i].extend(label_indices[start:end].tolist())
                start = end

        partitions = []
        for ci in client_indices:
            idx = np.array(ci, dtype=int)
            if len(idx) > 0:
                partitions.append((self.X[idx], self.y[idx]))
            else:
                partitions.append((np.empty((0, self.X.shape[1])), np.empty(0)))

        logger.info(
            "Non-IID partition (alpha=%.2f): %d clients, sizes=%s",
            alpha,
            n_clients,
            [len(ci) for ci in client_indices],
        )
        return partitions

    def quantity_skew(
        self,
        n_clients: int,
        min_samples: int = 10,
        max_samples: int | None = None,
    ) -> list[Tuple[np.ndarray, np.ndarray]]:
        """Partition with varying quantities per client.

        Each client gets a random number of samples between min_samples
        and max_samples, simulating organizations of different sizes.

        Args:
            n_clients: Number of clients.
            min_samples: Minimum samples per client.
            max_samples: Maximum samples per client (default: total / n_clients * 2).

        Returns:
            List of (X_client, y_client) tuples.

        Raises:
            ValueError: If parameters are invalid or insufficient data.
        """
        if n_clients <= 0:
            raise ValueError("n_clients must be positive")
        if min_samples <= 0:
            raise ValueError("min_samples must be positive")

        n_total = len(self.X)
        if max_samples is None:
            max_samples = max(min_samples + 1, (n_total // n_clients) * 2)

        if min_samples * n_clients > n_total:
            raise ValueError(
                f"Cannot satisfy min_samples={min_samples} for {n_clients} clients "
                f"with only {n_total} samples"
            )

        indices = self.rng.permutation(n_total)
        partitions: list[Tuple[np.ndarray, np.ndarray]] = []
        offset = 0

        for i in range(n_clients):
            remaining = n_total - offset
            remaining_clients = n_clients - i
            # Ensure enough left for remaining clients
            max_allowed = remaining - (remaining_clients - 1) * min_samples
            actual_max = min(max_samples, max_allowed)
            actual_max = max(actual_max, min_samples)

            size = self.rng.randint(min_samples, actual_max + 1)
            client_idx = indices[offset : offset + size]
            partitions.append((self.X[client_idx], self.y[client_idx]))
            offset += size

        # Assign any leftover to the last client
        if offset < n_total:
            last_X, last_y = partitions[-1]
            extra_idx = indices[offset:]
            partitions[-1] = (
                np.vstack([last_X, self.X[extra_idx]]),
                np.concatenate([last_y, self.y[extra_idx]]),
            )

        logger.info(
            "Quantity skew: %d clients, sizes=%s",
            n_clients,
            [len(p[0]) for p in partitions],
        )
        return partitions
