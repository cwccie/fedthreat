"""Tests for aggregation strategies."""

from __future__ import annotations

import numpy as np
import pytest

from fedthreat.aggregation import fed_avg, fed_median, trim_mean
from fedthreat.models import ClientUpdate, ModelWeights


class TestFedAvg:
    def test_single_update(self):
        update = ClientUpdate(
            weights=ModelWeights(arrays={"W": np.array([1.0, 2.0])}),
            num_samples=100,
        )
        result = fed_avg([update])
        np.testing.assert_array_almost_equal(result.arrays["W"], [1.0, 2.0])

    def test_equal_weight_average(self):
        updates = [
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([1.0, 0.0])}),
                num_samples=100,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([3.0, 4.0])}),
                num_samples=100,
            ),
        ]
        result = fed_avg(updates)
        np.testing.assert_array_almost_equal(result.arrays["W"], [2.0, 2.0])

    def test_weighted_average(self, sample_updates):
        result = fed_avg(sample_updates)
        # Client 0: 100 samples, Client 1: 200 samples, Client 2: 100 samples
        # Total: 400
        # W = (100/400)*[1,2,3] + (200/400)*[2,3,4] + (100/400)*[3,4,5]
        #   = [0.25, 0.5, 0.75] + [1.0, 1.5, 2.0] + [0.75, 1.0, 1.25]
        #   = [2.0, 3.0, 4.0]
        expected_W = np.array([2.0, 3.0, 4.0])
        np.testing.assert_array_almost_equal(result.arrays["W"], expected_W)

        # b = (100/400)*0.1 + (200/400)*0.2 + (100/400)*0.3 = 0.025 + 0.1 + 0.075 = 0.2
        np.testing.assert_array_almost_equal(result.arrays["b"], [0.2])

    def test_empty_updates_raises(self):
        with pytest.raises(ValueError, match="empty list"):
            fed_avg([])

    def test_zero_samples_raises(self):
        update = ClientUpdate(
            weights=ModelWeights(arrays={"W": np.array([1.0])}),
            num_samples=0,
        )
        with pytest.raises(ValueError, match="zero"):
            fed_avg([update])

    def test_mismatched_keys_raises(self):
        updates = [
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([1.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"V": np.array([1.0])}),
                num_samples=10,
            ),
        ]
        with pytest.raises(ValueError, match="same parameter keys"):
            fed_avg(updates)


class TestFedMedian:
    def test_median_of_three(self, sample_updates):
        result = fed_median(sample_updates)
        # Median of [1,2,3], [2,3,4], [3,4,5] = [2,3,4]
        np.testing.assert_array_almost_equal(result.arrays["W"], [2.0, 3.0, 4.0])
        np.testing.assert_array_almost_equal(result.arrays["b"], [0.2])

    def test_median_with_outlier(self):
        updates = [
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([1.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([2.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([100.0])}),
                num_samples=10,
            ),
        ]
        result = fed_median(updates)
        # Median suppresses the outlier
        np.testing.assert_array_almost_equal(result.arrays["W"], [2.0])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            fed_median([])


class TestTrimMean:
    def test_no_trimming(self, sample_updates):
        result = trim_mean(sample_updates, trim_ratio=0.0)
        # No trimming = simple mean (not weighted by samples)
        expected_W = np.mean([[1, 2, 3], [2, 3, 4], [3, 4, 5]], axis=0)
        np.testing.assert_array_almost_equal(result.arrays["W"], expected_W)

    def test_trim_outliers(self):
        updates = [
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([0.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([1.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([1.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([1.0])}),
                num_samples=10,
            ),
            ClientUpdate(
                weights=ModelWeights(arrays={"W": np.array([100.0])}),
                num_samples=10,
            ),
        ]
        result = trim_mean(updates, trim_ratio=0.2)
        # Trim 1 from each end (5 * 0.2 = 1), keeping middle 3 values [1, 1, 1]
        np.testing.assert_array_almost_equal(result.arrays["W"], [1.0])

    def test_invalid_trim_ratio(self, sample_updates):
        with pytest.raises(ValueError, match="trim_ratio"):
            trim_mean(sample_updates, trim_ratio=0.5)

    def test_negative_trim_ratio(self, sample_updates):
        with pytest.raises(ValueError, match="trim_ratio"):
            trim_mean(sample_updates, trim_ratio=-0.1)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            trim_mean([])
