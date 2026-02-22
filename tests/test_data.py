"""Tests for data partitioning utilities."""

from __future__ import annotations

import numpy as np
import pytest

from fedthreat.data import DataPartitioner


@pytest.fixture
def partitioner(synthetic_data):
    X, y, _ = synthetic_data
    return DataPartitioner(X, y, seed=42)


class TestDataPartitioner:
    def test_creation(self, synthetic_data):
        X, y, _ = synthetic_data
        dp = DataPartitioner(X, y)
        assert len(dp.X) == len(dp.y) == 1000

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same number"):
            DataPartitioner(np.zeros((10, 5)), np.zeros(11))


class TestIIDPartition:
    def test_basic_partition(self, partitioner):
        parts = partitioner.iid_partition(5)
        assert len(parts) == 5
        total_samples = sum(len(p[0]) for p in parts)
        assert total_samples == 1000

    def test_single_client(self, partitioner):
        parts = partitioner.iid_partition(1)
        assert len(parts) == 1
        assert len(parts[0][0]) == 1000

    def test_equal_split(self, partitioner):
        parts = partitioner.iid_partition(5)
        sizes = [len(p[0]) for p in parts]
        assert max(sizes) - min(sizes) <= 1  # At most 1 difference

    def test_feature_shape_preserved(self, partitioner):
        parts = partitioner.iid_partition(3)
        for X_part, y_part in parts:
            assert X_part.shape[1] == 10
            assert len(X_part) == len(y_part)

    def test_invalid_n_clients(self, partitioner):
        with pytest.raises(ValueError, match="positive"):
            partitioner.iid_partition(0)

    def test_too_many_clients(self, partitioner):
        with pytest.raises(ValueError, match="exceed"):
            partitioner.iid_partition(2000)

    def test_all_data_assigned(self, partitioner):
        parts = partitioner.iid_partition(7)
        all_X = np.vstack([p[0] for p in parts])
        assert len(all_X) == 1000


class TestNonIIDPartition:
    def test_basic_partition(self, partitioner):
        parts = partitioner.non_iid_partition(5, alpha=0.5)
        assert len(parts) == 5
        total = sum(len(p[0]) for p in parts)
        assert total == 1000

    def test_low_alpha_creates_heterogeneity(self, partitioner):
        parts = partitioner.non_iid_partition(5, alpha=0.01)
        # With very low alpha, some clients should have skewed distributions
        label_counts = []
        for X_part, y_part in parts:
            if len(y_part) > 0:
                unique, counts = np.unique(y_part, return_counts=True)
                if len(unique) == 2:
                    ratio = min(counts) / max(counts)
                    label_counts.append(ratio)
                else:
                    label_counts.append(0.0)  # Only one class

        # At least one client should have significantly skewed data
        assert any(r < 0.3 for r in label_counts)

    def test_high_alpha_is_more_uniform(self, partitioner):
        parts = partitioner.non_iid_partition(5, alpha=1000.0)
        # High alpha should be close to uniform
        for X_part, y_part in parts:
            if len(y_part) > 10:
                unique, counts = np.unique(y_part, return_counts=True)
                if len(unique) == 2:
                    ratio = min(counts) / max(counts)
                    assert ratio > 0.3  # Roughly balanced

    def test_invalid_alpha(self, partitioner):
        with pytest.raises(ValueError, match="alpha"):
            partitioner.non_iid_partition(5, alpha=0.0)

    def test_invalid_n_clients(self, partitioner):
        with pytest.raises(ValueError, match="positive"):
            partitioner.non_iid_partition(0)


class TestQuantitySkew:
    def test_basic_partition(self, partitioner):
        parts = partitioner.quantity_skew(5, min_samples=10)
        assert len(parts) == 5
        total = sum(len(p[0]) for p in parts)
        assert total == 1000

    def test_min_samples_enforced(self, partitioner):
        parts = partitioner.quantity_skew(5, min_samples=50)
        for X_part, _ in parts:
            assert len(X_part) >= 50

    def test_varying_sizes(self, partitioner):
        parts = partitioner.quantity_skew(5, min_samples=10, max_samples=500)
        sizes = [len(p[0]) for p in parts]
        # Should have some variance in sizes
        assert max(sizes) > min(sizes)

    def test_invalid_n_clients(self, partitioner):
        with pytest.raises(ValueError, match="positive"):
            partitioner.quantity_skew(0)

    def test_invalid_min_samples(self, partitioner):
        with pytest.raises(ValueError, match="min_samples"):
            partitioner.quantity_skew(5, min_samples=0)

    def test_insufficient_data(self, partitioner):
        with pytest.raises(ValueError, match="Cannot satisfy"):
            partitioner.quantity_skew(5, min_samples=500)

    def test_feature_shape(self, partitioner):
        parts = partitioner.quantity_skew(3)
        for X_part, y_part in parts:
            assert X_part.shape[1] == 10
            assert len(X_part) == len(y_part)
