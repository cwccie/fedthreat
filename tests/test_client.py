"""Tests for federated client implementations."""

from __future__ import annotations

import numpy as np
import pytest

from fedthreat.client import FederatedClient, SimpleThreatClient
from fedthreat.models import ModelWeights, TrainingConfig


class TestSimpleThreatClient:
    def test_creation(self):
        client = SimpleThreatClient("c0", n_features=10)
        assert client.client_id == "c0"
        assert client.weights is not None
        assert client.weights.arrays["W"].shape == (10,)
        assert client.weights.arrays["b"].shape == (1,)

    def test_set_weights(self):
        client = SimpleThreatClient("c0", n_features=3)
        new_weights = ModelWeights(
            arrays={"W": np.array([1.0, 2.0, 3.0]), "b": np.array([0.5])}
        )
        client.set_weights(new_weights)
        np.testing.assert_array_equal(client.weights.arrays["W"], [1.0, 2.0, 3.0])

        # Verify deep copy
        new_weights.arrays["W"][0] = 999.0
        assert client.weights.arrays["W"][0] == 1.0

    def test_train_returns_update(self, small_data, default_config):
        X, y = small_data
        client = SimpleThreatClient("c0", n_features=X.shape[1])
        update = client.train((X, y), default_config)

        assert update.num_samples == len(X)
        assert "loss" in update.metrics
        assert "client_id" in update.metrics
        assert update.metrics["client_id"] == "c0"
        assert update.weights.arrays["W"].shape == (X.shape[1],)

    def test_train_reduces_loss(self, small_data):
        X, y = small_data
        config = TrainingConfig(epochs=20, lr=0.1, batch_size=32)
        client = SimpleThreatClient("c0", n_features=X.shape[1])
        update = client.train((X, y), config)

        loss_history = update.metrics["loss_history"]
        assert len(loss_history) == 20
        # Loss should generally decrease over epochs
        assert loss_history[-1] < loss_history[0]

    def test_train_with_dp(self, small_data, dp_config):
        X, y = small_data
        client = SimpleThreatClient("c0", n_features=X.shape[1])
        update = client.train((X, y), dp_config)

        assert update.metrics.get("dp_applied") is True
        assert update.metrics["dp_epsilon"] == 1.0

    def test_evaluate(self, small_data):
        X, y = small_data
        client = SimpleThreatClient("c0", n_features=X.shape[1])

        # Train first
        config = TrainingConfig(epochs=10, lr=0.1)
        client.train((X, y), config)

        metrics = client.evaluate((X, y))
        assert "accuracy" in metrics
        assert "loss" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert metrics["num_samples"] == len(y)

    def test_evaluate_untrained(self, small_data):
        X, y = small_data
        client = SimpleThreatClient("c0", n_features=X.shape[1])
        # Untrained model should still produce valid metrics
        metrics = client.evaluate((X, y))
        assert "accuracy" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_sigmoid_numerical_stability(self):
        client = SimpleThreatClient("c0", n_features=1)
        # Very large positive and negative values
        z = np.array([-1000.0, -100.0, 0.0, 100.0, 1000.0])
        result = client._sigmoid(z)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))
        assert result[0] < 1e-10
        assert abs(result[2] - 0.5) < 1e-10
        assert result[4] > 1.0 - 1e-10

    def test_multiple_training_rounds(self, small_data, default_config):
        X, y = small_data
        client = SimpleThreatClient("c0", n_features=X.shape[1])

        # Train multiple rounds, model should retain state
        update1 = client.train((X, y), default_config)
        loss1 = update1.metrics["loss"]

        update2 = client.train((X, y), default_config)
        loss2 = update2.metrics["loss"]

        # Second round should generally have equal or lower loss
        # (starting from trained weights)
        assert loss2 <= loss1 + 0.1  # Allow small fluctuation


class TestFederatedClientABC:
    def test_cannot_instantiate_base(self):
        with pytest.raises(TypeError):
            FederatedClient("abstract")  # type: ignore[abstract]
