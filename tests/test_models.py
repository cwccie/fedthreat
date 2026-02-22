"""Tests for core data models."""

from __future__ import annotations

import numpy as np

from fedthreat.models import (
    ClientUpdate,
    GlobalModel,
    ModelWeights,
    TrainingConfig,
)


class TestModelWeights:
    def test_empty_weights(self):
        w = ModelWeights()
        assert w.arrays == {}
        assert w.keys() == []

    def test_weights_with_arrays(self, sample_weights):
        assert set(sample_weights.keys()) == {"W", "b"}
        assert sample_weights.arrays["W"].shape == (3,)
        assert sample_weights.arrays["b"].shape == (1,)

    def test_copy_is_deep(self, sample_weights):
        copy = sample_weights.copy()
        copy.arrays["W"][0] = 999.0
        assert sample_weights.arrays["W"][0] == 1.0

    def test_equality(self):
        w1 = ModelWeights(arrays={"a": np.array([1.0, 2.0])})
        w2 = ModelWeights(arrays={"a": np.array([1.0, 2.0])})
        assert w1 == w2

    def test_inequality_different_values(self):
        w1 = ModelWeights(arrays={"a": np.array([1.0, 2.0])})
        w2 = ModelWeights(arrays={"a": np.array([1.0, 3.0])})
        assert w1 != w2

    def test_inequality_different_keys(self):
        w1 = ModelWeights(arrays={"a": np.array([1.0])})
        w2 = ModelWeights(arrays={"b": np.array([1.0])})
        assert w1 != w2

    def test_equality_with_non_weights(self):
        w = ModelWeights(arrays={"a": np.array([1.0])})
        assert w != "not_weights"


class TestTrainingConfig:
    def test_defaults(self):
        config = TrainingConfig()
        assert config.epochs == 1
        assert config.lr == 0.01
        assert config.batch_size == 32
        assert config.dp_epsilon is None
        assert config.dp_delta == 1e-5
        assert config.dp_max_grad_norm == 1.0

    def test_custom_values(self):
        config = TrainingConfig(epochs=5, lr=0.001, batch_size=64, dp_epsilon=2.0)
        assert config.epochs == 5
        assert config.lr == 0.001
        assert config.batch_size == 64
        assert config.dp_epsilon == 2.0


class TestClientUpdate:
    def test_creation(self, sample_weights):
        update = ClientUpdate(
            weights=sample_weights,
            num_samples=100,
            metrics={"loss": 0.5},
        )
        assert update.num_samples == 100
        assert update.metrics["loss"] == 0.5

    def test_default_metrics(self, sample_weights):
        update = ClientUpdate(weights=sample_weights, num_samples=50)
        assert update.metrics == {}


class TestGlobalModel:
    def test_creation(self, sample_weights):
        gm = GlobalModel(
            weights=sample_weights,
            round_num=3,
            metrics={"avg_loss": 0.25},
        )
        assert gm.round_num == 3
        assert gm.metrics["avg_loss"] == 0.25

    def test_default_metrics(self, sample_weights):
        gm = GlobalModel(weights=sample_weights, round_num=1)
        assert gm.metrics == {}
