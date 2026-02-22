"""Evaluation metrics for federated threat detection models."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Accuracy as a float in [0, 1].
    """
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, int]:
    """Compute binary confusion matrix.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).

    Returns:
        Dictionary with tp, fp, tn, fn counts.
    """
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute precision (positive predictive value).

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Precision score. Returns 0.0 if no positive predictions.
    """
    cm = confusion_matrix(y_true, y_pred)
    denom = cm["tp"] + cm["fp"]
    return cm["tp"] / denom if denom > 0 else 0.0


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute recall (sensitivity / true positive rate).

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Recall score. Returns 0.0 if no actual positives.
    """
    cm = confusion_matrix(y_true, y_pred)
    denom = cm["tp"] + cm["fn"]
    return cm["tp"] / denom if denom > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute F1 score (harmonic mean of precision and recall).

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        F1 score. Returns 0.0 if precision + recall = 0.
    """
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute a full suite of binary classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with accuracy, precision, recall, f1, and confusion matrix.
    """
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "num_samples": len(y_true),
    }


def effective_epsilon(
    per_round_epsilon: float,
    num_rounds: int,
    composition: str = "simple",
) -> float:
    """Compute effective privacy epsilon after N rounds.

    Args:
        per_round_epsilon: Epsilon spent per round.
        num_rounds: Number of federated rounds.
        composition: Composition method ("simple" or "advanced").
            - "simple": Linear composition (epsilon * N).
            - "advanced": Advanced composition theorem
              (sqrt(2 * N * ln(1/delta')) * eps + N * eps * (e^eps - 1)).
              Uses simplified bound: eps * sqrt(2 * N * ln(1/delta'))
              where delta' = 1e-5.

    Returns:
        Total effective epsilon.

    Raises:
        ValueError: If parameters are invalid.
    """
    if per_round_epsilon <= 0:
        raise ValueError("per_round_epsilon must be positive")
    if num_rounds <= 0:
        raise ValueError("num_rounds must be positive")

    if composition == "simple":
        return per_round_epsilon * num_rounds
    elif composition == "advanced":
        # Advanced composition theorem (simplified form)
        delta_prime = 1e-5
        return per_round_epsilon * math.sqrt(2.0 * num_rounds * math.log(1.0 / delta_prime))
    else:
        raise ValueError(f"Unknown composition method: {composition}")


def privacy_report(
    per_round_epsilon: float,
    num_rounds: int,
    delta: float = 1e-5,
) -> Dict[str, Any]:
    """Generate a privacy budget report.

    Args:
        per_round_epsilon: Epsilon spent per round.
        num_rounds: Number of rounds completed.
        delta: Per-round delta.

    Returns:
        Dictionary with simple and advanced composition results.
    """
    return {
        "per_round_epsilon": per_round_epsilon,
        "per_round_delta": delta,
        "num_rounds": num_rounds,
        "total_epsilon_simple": effective_epsilon(
            per_round_epsilon, num_rounds, "simple"
        ),
        "total_epsilon_advanced": effective_epsilon(
            per_round_epsilon, num_rounds, "advanced"
        ),
        "total_delta_simple": delta * num_rounds,
    }
