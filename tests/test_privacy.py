"""Tests for differential privacy utilities."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fedthreat.models import ClientUpdate, ModelWeights
from fedthreat.privacy import DPClientWrapper, PrivacyAccountant


class TestDPClientWrapper:
    def test_creation(self):
        dp = DPClientWrapper(max_grad_norm=1.0, epsilon=1.0, delta=1e-5)
        assert dp.max_grad_norm == 1.0
        assert dp.epsilon == 1.0
        assert dp.noise_multiplier > 0

    def test_noise_multiplier_calibration(self):
        dp = DPClientWrapper(max_grad_norm=1.0, epsilon=1.0, delta=1e-5)
        expected_sigma = math.sqrt(2.0 * math.log(1.25 / 1e-5)) * 1.0 / 1.0
        assert abs(dp.noise_multiplier - expected_sigma) < 1e-6

    def test_custom_noise_multiplier(self):
        dp = DPClientWrapper(
            max_grad_norm=1.0, epsilon=1.0, delta=1e-5, noise_multiplier=5.0
        )
        assert dp.noise_multiplier == 5.0

    def test_invalid_grad_norm(self):
        with pytest.raises(ValueError, match="max_grad_norm"):
            DPClientWrapper(max_grad_norm=0.0, epsilon=1.0, delta=1e-5)

    def test_invalid_epsilon(self):
        with pytest.raises(ValueError, match="epsilon"):
            DPClientWrapper(max_grad_norm=1.0, epsilon=-1.0, delta=1e-5)

    def test_invalid_delta(self):
        with pytest.raises(ValueError, match="delta"):
            DPClientWrapper(max_grad_norm=1.0, epsilon=1.0, delta=0.0)
        with pytest.raises(ValueError, match="delta"):
            DPClientWrapper(max_grad_norm=1.0, epsilon=1.0, delta=1.0)

    def test_clipping_reduces_norm(self):
        dp = DPClientWrapper(
            max_grad_norm=0.1, epsilon=100.0, delta=1e-5, noise_multiplier=0.0
        )
        reference = ModelWeights(arrays={"W": np.zeros(10)})
        update = ClientUpdate(
            weights=ModelWeights(arrays={"W": np.ones(10) * 10.0}),
            num_samples=100,
        )
        result = dp.apply(update, reference)

        # The update norm should be <= max_grad_norm
        update_norm = np.linalg.norm(result.weights.arrays["W"])
        assert update_norm <= 0.1 + 1e-6

    def test_noise_added(self):
        np.random.seed(42)
        dp = DPClientWrapper(max_grad_norm=10.0, epsilon=0.1, delta=1e-5)
        reference = ModelWeights(arrays={"W": np.zeros(100)})
        update = ClientUpdate(
            weights=ModelWeights(arrays={"W": np.ones(100) * 0.5}),
            num_samples=100,
        )
        result = dp.apply(update, reference)

        # With noise, result should differ from the original update
        diff = np.abs(result.weights.arrays["W"] - 0.5)
        assert np.max(diff) > 0.01  # Noise should be noticeable

    def test_dp_metrics_added(self):
        dp = DPClientWrapper(max_grad_norm=1.0, epsilon=1.0, delta=1e-5)
        reference = ModelWeights(arrays={"W": np.zeros(5)})
        update = ClientUpdate(
            weights=ModelWeights(arrays={"W": np.ones(5) * 0.1}),
            num_samples=50,
            metrics={"loss": 0.5},
        )
        result = dp.apply(update, reference)
        assert result.metrics["dp_applied"] is True
        assert result.metrics["dp_epsilon"] == 1.0
        assert result.metrics["dp_delta"] == 1e-5
        assert result.metrics["loss"] == 0.5  # Original metrics preserved

    def test_small_update_not_clipped(self):
        dp = DPClientWrapper(
            max_grad_norm=100.0, epsilon=100.0, delta=1e-5, noise_multiplier=0.0
        )
        reference = ModelWeights(arrays={"W": np.zeros(3)})
        update = ClientUpdate(
            weights=ModelWeights(arrays={"W": np.array([0.1, 0.1, 0.1])}),
            num_samples=100,
        )
        result = dp.apply(update, reference)
        # Update norm = sqrt(0.03) ~ 0.17, well below clip bound of 100
        np.testing.assert_array_almost_equal(
            result.weights.arrays["W"], [0.1, 0.1, 0.1]
        )


class TestPrivacyAccountant:
    def test_initial_state(self):
        pa = PrivacyAccountant()
        assert pa.total_epsilon == 0.0
        assert pa.total_delta == 0.0
        assert pa.num_rounds == 0

    def test_record_round(self):
        pa = PrivacyAccountant()
        pa.record_round(1.0, 1e-5)
        assert pa.total_epsilon == 1.0
        assert pa.total_delta == 1e-5
        assert pa.num_rounds == 1

    def test_cumulative_tracking(self):
        pa = PrivacyAccountant()
        pa.record_round(1.0, 1e-5)
        pa.record_round(1.0, 1e-5)
        pa.record_round(1.0, 1e-5)
        assert pa.total_epsilon == 3.0
        assert pa.num_rounds == 3

    def test_budget_enforcement(self):
        pa = PrivacyAccountant(budget_epsilon=5.0)
        pa.record_round(2.0, 1e-5)
        pa.record_round(2.0, 1e-5)
        with pytest.raises(ValueError, match="budget exceeded"):
            pa.record_round(2.0, 1e-5)

    def test_delta_budget_enforcement(self):
        pa = PrivacyAccountant(budget_delta=1e-4)
        for _ in range(10):
            pa.record_round(1.0, 1e-5)
        with pytest.raises(ValueError, match="Delta budget"):
            pa.record_round(1.0, 1e-5)

    def test_remaining_epsilon(self):
        pa = PrivacyAccountant(budget_epsilon=10.0)
        pa.record_round(3.0, 1e-5)
        assert pa.remaining_epsilon() == 7.0

    def test_remaining_epsilon_unlimited(self):
        pa = PrivacyAccountant()
        pa.record_round(100.0, 1e-5)
        assert pa.remaining_epsilon() is None

    def test_remaining_delta(self):
        pa = PrivacyAccountant(budget_delta=1e-3)
        pa.record_round(1.0, 1e-5)
        remaining = pa.remaining_delta()
        assert remaining is not None
        assert abs(remaining - (1e-3 - 1e-5)) < 1e-10

    def test_rounds_history(self):
        pa = PrivacyAccountant()
        pa.record_round(1.0, 1e-5)
        pa.record_round(2.0, 2e-5)
        assert pa.rounds == [(1.0, 1e-5), (2.0, 2e-5)]
