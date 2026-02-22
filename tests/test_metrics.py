"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from fedthreat.metrics import (
    accuracy,
    confusion_matrix,
    effective_epsilon,
    evaluate_model,
    f1_score,
    precision,
    privacy_report,
    recall,
)


class TestAccuracy:
    def test_perfect_accuracy(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        assert accuracy(y_true, y_pred) == 1.0

    def test_zero_accuracy(self):
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 1])
        assert accuracy(y_true, y_pred) == 0.0

    def test_partial_accuracy(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 0, 0, 1])
        assert accuracy(y_true, y_pred) == 0.75


class TestConfusionMatrix:
    def test_all_correct(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        cm = confusion_matrix(y_true, y_pred)
        assert cm == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}

    def test_all_fp(self):
        y_true = np.array([0, 0, 0])
        y_pred = np.array([1, 1, 1])
        cm = confusion_matrix(y_true, y_pred)
        assert cm["fp"] == 3
        assert cm["tp"] == 0
        assert cm["tn"] == 0
        assert cm["fn"] == 0

    def test_mixed(self):
        y_true = np.array([1, 0, 1, 0, 1])
        y_pred = np.array([1, 1, 0, 0, 1])
        cm = confusion_matrix(y_true, y_pred)
        assert cm["tp"] == 2
        assert cm["fp"] == 1
        assert cm["tn"] == 1
        assert cm["fn"] == 1


class TestPrecision:
    def test_perfect_precision(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0])
        assert precision(y_true, y_pred) == 1.0

    def test_zero_precision(self):
        y_true = np.array([0, 0, 0])
        y_pred = np.array([1, 1, 1])
        assert precision(y_true, y_pred) == 0.0

    def test_no_positive_predictions(self):
        y_true = np.array([1, 1, 1])
        y_pred = np.array([0, 0, 0])
        assert precision(y_true, y_pred) == 0.0


class TestRecall:
    def test_perfect_recall(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 1, 1, 1])
        assert recall(y_true, y_pred) == 1.0

    def test_zero_recall(self):
        y_true = np.array([1, 1, 1])
        y_pred = np.array([0, 0, 0])
        assert recall(y_true, y_pred) == 0.0

    def test_no_actual_positives(self):
        y_true = np.array([0, 0, 0])
        y_pred = np.array([1, 1, 1])
        assert recall(y_true, y_pred) == 0.0


class TestF1Score:
    def test_perfect_f1(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        assert f1_score(y_true, y_pred) == 1.0

    def test_zero_f1(self):
        y_true = np.array([1, 1])
        y_pred = np.array([0, 0])
        assert f1_score(y_true, y_pred) == 0.0

    def test_f1_calculation(self):
        # TP=2, FP=1, FN=0 => P=2/3, R=1.0 => F1 = 2*(2/3)*1/(2/3+1) = 4/5 = 0.8
        y_true = np.array([1, 0, 1])
        y_pred = np.array([1, 1, 1])
        expected = 0.8
        assert abs(f1_score(y_true, y_pred) - expected) < 1e-10


class TestEvaluateModel:
    def test_full_evaluation(self):
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 0])
        result = evaluate_model(y_true, y_pred)

        assert "accuracy" in result
        assert "precision" in result
        assert "recall" in result
        assert "f1" in result
        assert "confusion_matrix" in result
        assert result["num_samples"] == 5
        assert result["accuracy"] == 0.6


class TestEffectiveEpsilon:
    def test_simple_composition(self):
        eps = effective_epsilon(1.0, 10, composition="simple")
        assert eps == 10.0

    def test_advanced_composition(self):
        eps = effective_epsilon(1.0, 10, composition="advanced")
        # Advanced composition gives tighter bounds for small epsilon
        assert eps > 0
        # For small epsilon, advanced is tighter than simple
        eps_small = effective_epsilon(0.01, 100, composition="advanced")
        eps_simple = effective_epsilon(0.01, 100, composition="simple")
        assert eps_small < eps_simple

    def test_invalid_epsilon(self):
        with pytest.raises(ValueError, match="positive"):
            effective_epsilon(-1.0, 10)

    def test_invalid_rounds(self):
        with pytest.raises(ValueError, match="positive"):
            effective_epsilon(1.0, 0)

    def test_unknown_composition(self):
        with pytest.raises(ValueError, match="Unknown"):
            effective_epsilon(1.0, 10, composition="unknown")


class TestPrivacyReport:
    def test_report_structure(self):
        report = privacy_report(1.0, 10)
        assert report["per_round_epsilon"] == 1.0
        assert report["num_rounds"] == 10
        assert report["total_epsilon_simple"] == 10.0
        assert "total_epsilon_advanced" in report
        assert report["total_delta_simple"] == 10 * 1e-5
