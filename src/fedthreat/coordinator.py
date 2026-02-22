"""Federated learning coordinator for managing training rounds."""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

from fedthreat.aggregation import fed_avg, fed_median, trim_mean
from fedthreat.client import FederatedClient
from fedthreat.models import (
    ClientUpdate,
    GlobalModel,
    ModelWeights,
    TrainingConfig,
)
from fedthreat.privacy import PrivacyAccountant

logger = logging.getLogger(__name__)

AGGREGATION_STRATEGIES = {
    "fedavg": fed_avg,
    "fedmedian": fed_median,
    "trim_mean": trim_mean,
}


class FederatedCoordinator:
    """Manages federated learning rounds across multiple clients.

    Coordinates the FL training loop: distribute global model to clients,
    collect local updates, aggregate, and update the global model.

    Args:
        initial_weights: Starting model weights.
        aggregation: Aggregation strategy name ("fedavg", "fedmedian", "trim_mean").
        client_fraction: Fraction of clients to select per round (1.0 = all).
        privacy_accountant: Optional accountant for tracking DP budget.
    """

    def __init__(
        self,
        initial_weights: ModelWeights,
        aggregation: str = "fedavg",
        client_fraction: float = 1.0,
        privacy_accountant: PrivacyAccountant | None = None,
    ) -> None:
        if aggregation not in AGGREGATION_STRATEGIES:
            raise ValueError(
                f"Unknown aggregation strategy: {aggregation}. "
                f"Choose from: {list(AGGREGATION_STRATEGIES.keys())}"
            )
        if not 0.0 < client_fraction <= 1.0:
            raise ValueError("client_fraction must be in (0.0, 1.0]")

        self.global_weights = initial_weights.copy()
        self.aggregation_fn = AGGREGATION_STRATEGIES[aggregation]
        self.aggregation_name = aggregation
        self.client_fraction = client_fraction
        self.clients: list[FederatedClient] = []
        self.round_num = 0
        self.history: list[GlobalModel] = []
        self.privacy_accountant = privacy_accountant

    def add_client(self, client: FederatedClient) -> None:
        """Register a client for federated training.

        Args:
            client: A FederatedClient instance to participate in training.
        """
        self.clients.append(client)
        logger.info("Added client %s (total: %d)", client.client_id, len(self.clients))

    def _select_clients(self) -> list[FederatedClient]:
        """Select a subset of clients for the current round."""
        n_selected = max(1, int(len(self.clients) * self.client_fraction))
        if n_selected >= len(self.clients):
            return list(self.clients)

        indices = np.random.choice(len(self.clients), size=n_selected, replace=False)
        selected = [self.clients[i] for i in indices]
        logger.info(
            "Selected %d/%d clients for round %d",
            len(selected),
            len(self.clients),
            self.round_num + 1,
        )
        return selected

    def run_round(
        self,
        client_data: dict[str, Tuple[np.ndarray, np.ndarray]],
        config: TrainingConfig,
    ) -> GlobalModel:
        """Execute one federated learning round.

        Args:
            client_data: Mapping of client_id -> (features, labels) training data.
            config: Training configuration for this round.

        Returns:
            GlobalModel with aggregated weights and round metrics.

        Raises:
            ValueError: If no clients are registered.
        """
        if not self.clients:
            raise ValueError("No clients registered")

        self.round_num += 1

        # Select clients
        selected = self._select_clients()

        # Distribute global model and collect updates
        updates: list[ClientUpdate] = []
        for client in selected:
            if client.client_id not in client_data:
                logger.warning(
                    "No data for client %s, skipping", client.client_id
                )
                continue

            client.set_weights(self.global_weights)
            update = client.train(client_data[client.client_id], config)
            updates.append(update)

        if not updates:
            raise ValueError("No client updates collected in this round")

        # Aggregate
        aggregated = self.aggregation_fn(updates)
        self.global_weights = aggregated

        # Track privacy if DP is enabled
        if config.dp_epsilon is not None and self.privacy_accountant is not None:
            self.privacy_accountant.record_round(config.dp_epsilon, config.dp_delta)

        # Compute round metrics
        avg_loss = float(np.mean([
            u.metrics.get("loss", 0.0) for u in updates
        ]))
        total_samples = sum(u.num_samples for u in updates)

        global_model = GlobalModel(
            weights=aggregated.copy(),
            round_num=self.round_num,
            metrics={
                "avg_loss": avg_loss,
                "total_samples": total_samples,
                "num_clients": len(updates),
                "aggregation": self.aggregation_name,
            },
        )

        self.history.append(global_model)

        logger.info(
            "Round %d complete: %d clients, %d samples, avg_loss=%.4f",
            self.round_num,
            len(updates),
            total_samples,
            avg_loss,
        )

        return global_model

    def run_training(
        self,
        client_data: dict[str, Tuple[np.ndarray, np.ndarray]],
        config: TrainingConfig,
        num_rounds: int,
    ) -> list[GlobalModel]:
        """Run multiple federated learning rounds.

        Args:
            client_data: Mapping of client_id -> (features, labels).
            config: Training configuration applied each round.
            num_rounds: Number of FL rounds to execute.

        Returns:
            List of GlobalModel snapshots, one per round.
        """
        results: list[GlobalModel] = []
        for r in range(num_rounds):
            logger.info("Starting round %d/%d", r + 1, num_rounds)
            result = self.run_round(client_data, config)
            results.append(result)

        return results

    def distribute_weights(self) -> None:
        """Push current global weights to all registered clients."""
        for client in self.clients:
            client.set_weights(self.global_weights)
        logger.info(
            "Distributed global weights to %d clients", len(self.clients)
        )

    def evaluate_global(
        self,
        client_data: dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, float]:
        """Evaluate the global model across all clients.

        Args:
            client_data: Mapping of client_id -> (features, labels) test data.

        Returns:
            Aggregated evaluation metrics.
        """
        self.distribute_weights()

        all_metrics: list[dict] = []
        total_samples = 0

        for client in self.clients:
            if client.client_id not in client_data:
                continue
            metrics = client.evaluate(client_data[client.client_id])
            all_metrics.append(metrics)
            total_samples += metrics.get("num_samples", 0)

        if not all_metrics:
            return {"accuracy": 0.0, "loss": 0.0, "num_clients": 0}

        # Weighted average of metrics
        weighted_acc = sum(
            m["accuracy"] * m.get("num_samples", 1) for m in all_metrics
        ) / max(total_samples, 1)
        weighted_loss = sum(
            m["loss"] * m.get("num_samples", 1) for m in all_metrics
        ) / max(total_samples, 1)

        return {
            "accuracy": float(weighted_acc),
            "loss": float(weighted_loss),
            "num_clients": len(all_metrics),
            "total_samples": total_samples,
        }
