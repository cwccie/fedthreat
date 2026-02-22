"""Federated learning client abstractions."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import numpy as np

from fedthreat.models import ClientUpdate, ModelWeights, TrainingConfig
from fedthreat.privacy import DPClientWrapper

logger = logging.getLogger(__name__)


class FederatedClient(ABC):
    """Base class for federated learning clients.

    Subclasses implement local training and evaluation logic.
    Each client represents one organization's local model.

    Attributes:
        client_id: Unique identifier for this client.
        weights: Current local model weights.
    """

    def __init__(self, client_id: str) -> None:
        self.client_id = client_id
        self.weights: ModelWeights | None = None

    def set_weights(self, weights: ModelWeights) -> None:
        """Update local model with global weights.

        Args:
            weights: New model weights from the coordinator.
        """
        self.weights = weights.copy()

    @abstractmethod
    def train(
        self,
        data: Tuple[np.ndarray, np.ndarray],
        config: TrainingConfig,
    ) -> ClientUpdate:
        """Run local training on the given data.

        Args:
            data: Tuple of (features, labels) numpy arrays.
            config: Training configuration.

        Returns:
            ClientUpdate containing updated weights and metrics.
        """

    @abstractmethod
    def evaluate(
        self,
        data: Tuple[np.ndarray, np.ndarray],
    ) -> Dict[str, Any]:
        """Evaluate the current model on the given data.

        Args:
            data: Tuple of (features, labels) numpy arrays.

        Returns:
            Dictionary of evaluation metrics.
        """


class SimpleThreatClient(FederatedClient):
    """Reference implementation: numpy logistic regression for binary threat classification.

    Trains a simple logistic regression model using mini-batch SGD.
    Supports optional differential privacy via DPClientWrapper.

    Args:
        client_id: Unique identifier for this client.
        n_features: Number of input features.
    """

    def __init__(self, client_id: str, n_features: int = 10) -> None:
        super().__init__(client_id)
        self.n_features = n_features
        # Initialize weights
        self.weights = ModelWeights(
            arrays={
                "W": np.zeros(n_features, dtype=np.float64),
                "b": np.zeros(1, dtype=np.float64),
            }
        )

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        return np.where(
            z >= 0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute probability of threat class.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Probability array of shape (n_samples,).
        """
        assert self.weights is not None
        z = X @ self.weights.arrays["W"] + self.weights.arrays["b"][0]
        return self._sigmoid(z)

    def train(
        self,
        data: Tuple[np.ndarray, np.ndarray],
        config: TrainingConfig,
    ) -> ClientUpdate:
        """Train logistic regression with mini-batch SGD.

        Args:
            data: Tuple of (X, y) where X is (n_samples, n_features) and y is (n_samples,).
            config: Training configuration.

        Returns:
            ClientUpdate with trained weights and loss metrics.
        """
        X, y = data
        n_samples = X.shape[0]

        if self.weights is None:
            self.weights = ModelWeights(
                arrays={
                    "W": np.zeros(self.n_features, dtype=np.float64),
                    "b": np.zeros(1, dtype=np.float64),
                }
            )

        reference_weights = self.weights.copy()

        # Local SGD training
        W = self.weights.arrays["W"].copy()
        b = self.weights.arrays["b"].copy()

        losses: list[float] = []

        for epoch in range(config.epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, config.batch_size):
                batch_idx = indices[start : start + config.batch_size]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]

                # Forward pass
                proba = self._sigmoid(X_batch @ W + b[0])

                # Binary cross-entropy loss
                eps = 1e-15
                proba_clipped = np.clip(proba, eps, 1 - eps)
                loss = -np.mean(
                    y_batch * np.log(proba_clipped)
                    + (1 - y_batch) * np.log(1 - proba_clipped)
                )
                epoch_loss += loss

                # Gradients
                error = proba - y_batch
                grad_W = X_batch.T @ error / len(batch_idx)
                grad_b = np.mean(error)

                # Update
                W -= config.lr * grad_W
                b[0] -= config.lr * grad_b
                n_batches += 1

            if n_batches > 0:
                losses.append(epoch_loss / n_batches)

        self.weights = ModelWeights(arrays={"W": W, "b": b})

        update = ClientUpdate(
            weights=self.weights.copy(),
            num_samples=n_samples,
            metrics={
                "loss": losses[-1] if losses else 0.0,
                "loss_history": losses,
                "client_id": self.client_id,
            },
        )

        # Apply DP if configured
        if config.dp_epsilon is not None:
            dp = DPClientWrapper(
                max_grad_norm=config.dp_max_grad_norm,
                epsilon=config.dp_epsilon,
                delta=config.dp_delta,
            )
            update = dp.apply(update, reference_weights)
            self.weights = update.weights.copy()

        logger.info(
            "Client %s: trained on %d samples, final loss=%.4f",
            self.client_id,
            n_samples,
            losses[-1] if losses else 0.0,
        )

        return update

    def evaluate(
        self,
        data: Tuple[np.ndarray, np.ndarray],
    ) -> Dict[str, Any]:
        """Evaluate model accuracy on the given data.

        Args:
            data: Tuple of (X, y) arrays.

        Returns:
            Dictionary with accuracy, loss metrics.
        """
        X, y = data
        proba = self._predict_proba(X)
        predictions = (proba >= 0.5).astype(int)

        accuracy = float(np.mean(predictions == y))

        eps = 1e-15
        proba_clipped = np.clip(proba, eps, 1 - eps)
        loss = float(
            -np.mean(
                y * np.log(proba_clipped)
                + (1 - y) * np.log(1 - proba_clipped)
            )
        )

        return {
            "accuracy": accuracy,
            "loss": loss,
            "num_samples": len(y),
            "client_id": self.client_id,
        }
