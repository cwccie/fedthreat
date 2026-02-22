"""Tests for federated learning coordinator."""

from __future__ import annotations

import numpy as np
import pytest

from fedthreat.client import SimpleThreatClient
from fedthreat.coordinator import FederatedCoordinator
from fedthreat.models import ModelWeights, TrainingConfig
from fedthreat.privacy import PrivacyAccountant


@pytest.fixture
def coordinator_setup(small_data, seed):
    """Set up coordinator with 3 clients and partitioned data."""
    X, y = small_data
    n_features = X.shape[1]

    initial_weights = ModelWeights(
        arrays={
            "W": np.zeros(n_features, dtype=np.float64),
            "b": np.zeros(1, dtype=np.float64),
        }
    )

    coordinator = FederatedCoordinator(initial_weights=initial_weights)

    # Create 3 clients
    for i in range(3):
        coordinator.add_client(SimpleThreatClient(f"c{i}", n_features=n_features))

    # Partition data into 3 roughly equal parts
    n = len(X)
    chunk = n // 3
    client_data = {
        "c0": (X[:chunk], y[:chunk]),
        "c1": (X[chunk : 2 * chunk], y[chunk : 2 * chunk]),
        "c2": (X[2 * chunk :], y[2 * chunk :]),
    }

    return coordinator, client_data


class TestFederatedCoordinator:
    def test_add_client(self, small_data):
        X, y = small_data
        n_features = X.shape[1]
        initial = ModelWeights(
            arrays={"W": np.zeros(n_features), "b": np.zeros(1)}
        )
        coord = FederatedCoordinator(initial_weights=initial)

        assert len(coord.clients) == 0
        coord.add_client(SimpleThreatClient("c0", n_features=n_features))
        assert len(coord.clients) == 1

    def test_invalid_aggregation(self):
        initial = ModelWeights(arrays={"W": np.zeros(3)})
        with pytest.raises(ValueError, match="Unknown aggregation"):
            FederatedCoordinator(initial_weights=initial, aggregation="invalid")

    def test_invalid_client_fraction(self):
        initial = ModelWeights(arrays={"W": np.zeros(3)})
        with pytest.raises(ValueError, match="client_fraction"):
            FederatedCoordinator(initial_weights=initial, client_fraction=0.0)

    def test_run_round(self, coordinator_setup, default_config):
        coordinator, client_data = coordinator_setup
        result = coordinator.run_round(client_data, default_config)

        assert result.round_num == 1
        assert "avg_loss" in result.metrics
        assert result.metrics["num_clients"] == 3
        assert result.weights.arrays["W"].shape == (5,)

    def test_run_multiple_rounds(self, coordinator_setup, default_config):
        coordinator, client_data = coordinator_setup
        results = coordinator.run_training(client_data, default_config, num_rounds=5)

        assert len(results) == 5
        assert results[0].round_num == 1
        assert results[4].round_num == 5

        # Loss should generally decrease
        first_loss = results[0].metrics["avg_loss"]
        last_loss = results[-1].metrics["avg_loss"]
        assert last_loss < first_loss + 0.5  # Allow some slack

    def test_no_clients_raises(self, default_config):
        initial = ModelWeights(arrays={"W": np.zeros(3)})
        coord = FederatedCoordinator(initial_weights=initial)
        with pytest.raises(ValueError, match="No clients"):
            coord.run_round({}, default_config)

    def test_client_fraction(self, small_data, seed):
        X, y = small_data
        n_features = X.shape[1]
        initial = ModelWeights(
            arrays={"W": np.zeros(n_features), "b": np.zeros(1)}
        )
        coord = FederatedCoordinator(
            initial_weights=initial, client_fraction=0.5
        )

        for i in range(4):
            coord.add_client(SimpleThreatClient(f"c{i}", n_features=n_features))

        chunk = len(X) // 4
        client_data = {
            f"c{i}": (X[i * chunk : (i + 1) * chunk], y[i * chunk : (i + 1) * chunk])
            for i in range(4)
        }

        result = coord.run_round(client_data, TrainingConfig(epochs=1))
        # Should have selected 2 out of 4 clients
        assert result.metrics["num_clients"] == 2

    def test_distribute_weights(self, coordinator_setup, default_config):
        coordinator, client_data = coordinator_setup
        coordinator.run_round(client_data, default_config)
        coordinator.distribute_weights()

        for client in coordinator.clients:
            assert client.weights is not None
            np.testing.assert_array_equal(
                client.weights.arrays["W"],
                coordinator.global_weights.arrays["W"],
            )

    def test_evaluate_global(self, coordinator_setup, default_config):
        coordinator, client_data = coordinator_setup
        coordinator.run_training(client_data, default_config, num_rounds=3)

        eval_metrics = coordinator.evaluate_global(client_data)
        assert "accuracy" in eval_metrics
        assert "loss" in eval_metrics
        assert eval_metrics["num_clients"] == 3
        assert 0.0 <= eval_metrics["accuracy"] <= 1.0

    def test_history_tracking(self, coordinator_setup, default_config):
        coordinator, client_data = coordinator_setup
        coordinator.run_training(client_data, default_config, num_rounds=3)
        assert len(coordinator.history) == 3

    def test_fedmedian_aggregation(self, small_data, seed):
        X, y = small_data
        n_features = X.shape[1]
        initial = ModelWeights(
            arrays={"W": np.zeros(n_features), "b": np.zeros(1)}
        )
        coord = FederatedCoordinator(
            initial_weights=initial, aggregation="fedmedian"
        )

        for i in range(3):
            coord.add_client(SimpleThreatClient(f"c{i}", n_features=n_features))

        chunk = len(X) // 3
        client_data = {
            f"c{i}": (X[i * chunk : (i + 1) * chunk], y[i * chunk : (i + 1) * chunk])
            for i in range(3)
        }

        result = coord.run_round(client_data, TrainingConfig(epochs=1))
        assert result.metrics["aggregation"] == "fedmedian"

    def test_with_privacy_accountant(self, coordinator_setup):
        coordinator, client_data = coordinator_setup
        accountant = PrivacyAccountant(budget_epsilon=5.0)
        coordinator.privacy_accountant = accountant

        config = TrainingConfig(epochs=1, dp_epsilon=1.0)
        coordinator.run_training(client_data, config, num_rounds=3)

        assert accountant.num_rounds == 3
        assert accountant.total_epsilon == 3.0
