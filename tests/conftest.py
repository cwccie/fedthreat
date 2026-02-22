"""Shared fixtures for fedthreat tests."""

from __future__ import annotations

import numpy as np
import pytest

from fedthreat.models import ClientUpdate, ModelWeights, TrainingConfig


@pytest.fixture
def seed():
    """Fixed random seed for reproducibility."""
    np.random.seed(42)
    return 42


@pytest.fixture
def synthetic_data(seed):
    """Synthetic binary classification dataset: 1000 samples, 10 features.

    Generates linearly separable data with some noise to simulate
    a threat/benign classification task.
    """
    n_samples = 1000
    n_features = 10

    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features)
    noise = np.random.randn(n_samples) * 0.3
    logits = X @ true_weights + noise
    y = (logits > 0).astype(float)

    return X, y, true_weights


@pytest.fixture
def small_data(seed):
    """Small dataset for quick tests: 100 samples, 5 features."""
    n_samples = 100
    n_features = 5

    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features)
    logits = X @ true_weights + np.random.randn(n_samples) * 0.2
    y = (logits > 0).astype(float)

    return X, y


@pytest.fixture
def sample_weights():
    """Sample model weights for testing."""
    return ModelWeights(
        arrays={
            "W": np.array([1.0, 2.0, 3.0]),
            "b": np.array([0.5]),
        }
    )


@pytest.fixture
def sample_updates():
    """Three client updates with known values for aggregation tests."""
    updates = [
        ClientUpdate(
            weights=ModelWeights(
                arrays={
                    "W": np.array([1.0, 2.0, 3.0]),
                    "b": np.array([0.1]),
                }
            ),
            num_samples=100,
            metrics={"loss": 0.5, "client_id": "c0"},
        ),
        ClientUpdate(
            weights=ModelWeights(
                arrays={
                    "W": np.array([2.0, 3.0, 4.0]),
                    "b": np.array([0.2]),
                }
            ),
            num_samples=200,
            metrics={"loss": 0.3, "client_id": "c1"},
        ),
        ClientUpdate(
            weights=ModelWeights(
                arrays={
                    "W": np.array([3.0, 4.0, 5.0]),
                    "b": np.array([0.3]),
                }
            ),
            num_samples=100,
            metrics={"loss": 0.4, "client_id": "c2"},
        ),
    ]
    return updates


@pytest.fixture
def default_config():
    """Default training configuration."""
    return TrainingConfig(epochs=2, lr=0.01, batch_size=32)


@pytest.fixture
def dp_config():
    """Training configuration with differential privacy."""
    return TrainingConfig(
        epochs=2,
        lr=0.01,
        batch_size=32,
        dp_epsilon=1.0,
        dp_delta=1e-5,
        dp_max_grad_norm=1.0,
    )
