"""Command-line interface for fedthreat."""

from __future__ import annotations

import json
import logging
import sys

import click
import numpy as np
import pandas as pd

from fedthreat.client import SimpleThreatClient
from fedthreat.coordinator import FederatedCoordinator
from fedthreat.data import DataPartitioner
from fedthreat.metrics import evaluate_model, privacy_report
from fedthreat.models import ModelWeights, TrainingConfig

logger = logging.getLogger("fedthreat")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


@click.group()
@click.version_option(package_name="fedthreat")
def cli() -> None:
    """Federated learning utilities for distributed threat detection."""


@cli.command()
@click.option("--clients", default=5, show_default=True, help="Number of FL clients.")
@click.option("--rounds", default=10, show_default=True, help="Number of FL rounds.")
@click.option("--samples", default=1000, show_default=True, help="Total synthetic samples.")
@click.option("--features", default=10, show_default=True, help="Number of features.")
@click.option("--epochs", default=3, show_default=True, help="Local training epochs per round.")
@click.option("--lr", default=0.01, show_default=True, help="Learning rate.")
@click.option("--dp-epsilon", default=None, type=float, help="DP epsilon (None to disable).")
@click.option("--aggregation", default="fedavg", show_default=True,
              type=click.Choice(["fedavg", "fedmedian", "trim_mean"]),
              help="Aggregation strategy.")
@click.option("--seed", default=42, show_default=True, help="Random seed.")
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
@click.option("--output", default=None, help="Output JSON file path.")
def simulate(
    clients: int,
    rounds: int,
    samples: int,
    features: int,
    epochs: int,
    lr: float,
    dp_epsilon: float | None,
    aggregation: str,
    seed: int,
    verbose: bool,
    output: str | None,
) -> None:
    """Run a federated learning simulation with synthetic threat data."""
    _setup_logging(verbose)

    np.random.seed(seed)
    click.echo(f"Generating synthetic dataset: {samples} samples, {features} features")

    # Generate linearly separable data
    X = np.random.randn(samples, features)
    true_weights = np.random.randn(features)
    noise = np.random.randn(samples) * 0.3
    logits = X @ true_weights + noise
    y = (logits > 0).astype(float)

    # Partition data
    partitioner = DataPartitioner(X, y, seed=seed)
    partitions = partitioner.iid_partition(clients)

    # Split each partition into train/test (80/20)
    train_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i, (X_part, y_part) in enumerate(partitions):
        n_train = int(len(X_part) * 0.8)
        cid = f"client_{i}"
        train_data[cid] = (X_part[:n_train], y_part[:n_train])
        test_data[cid] = (X_part[n_train:], y_part[n_train:])

    # Create coordinator and clients
    initial_weights = ModelWeights(
        arrays={
            "W": np.zeros(features, dtype=np.float64),
            "b": np.zeros(1, dtype=np.float64),
        }
    )

    coordinator = FederatedCoordinator(
        initial_weights=initial_weights,
        aggregation=aggregation,
    )

    for i in range(clients):
        client = SimpleThreatClient(f"client_{i}", n_features=features)
        coordinator.add_client(client)

    config = TrainingConfig(
        epochs=epochs,
        lr=lr,
        dp_epsilon=dp_epsilon,
    )

    click.echo(f"Starting FL simulation: {clients} clients, {rounds} rounds, aggregation={aggregation}")
    if dp_epsilon is not None:
        click.echo(f"Differential privacy enabled: epsilon={dp_epsilon}")

    # Run training
    history = coordinator.run_training(train_data, config, rounds)

    # Evaluate final model
    coordinator.distribute_weights()

    # Collect all test data for global evaluation
    all_test_X = np.vstack([test_data[f"client_{i}"][0] for i in range(clients)])
    all_test_y = np.concatenate([test_data[f"client_{i}"][1] for i in range(clients)])

    # Predict using global model
    W = coordinator.global_weights.arrays["W"]
    b = coordinator.global_weights.arrays["b"]
    logits_test = all_test_X @ W + b[0]
    y_pred = (1.0 / (1.0 + np.exp(-logits_test)) >= 0.5).astype(int)

    eval_metrics = evaluate_model(all_test_y.astype(int), y_pred)

    click.echo("\n--- Results ---")
    click.echo(f"Final accuracy:  {eval_metrics['accuracy']:.4f}")
    click.echo(f"Precision:       {eval_metrics['precision']:.4f}")
    click.echo(f"Recall:          {eval_metrics['recall']:.4f}")
    click.echo(f"F1 Score:        {eval_metrics['f1']:.4f}")
    click.echo(f"Confusion:       {eval_metrics['confusion_matrix']}")

    if dp_epsilon is not None:
        pr = privacy_report(dp_epsilon, rounds)
        click.echo("\n--- Privacy ---")
        click.echo(f"Per-round epsilon:      {pr['per_round_epsilon']:.4f}")
        click.echo(f"Total epsilon (simple): {pr['total_epsilon_simple']:.4f}")
        click.echo(f"Total epsilon (adv):    {pr['total_epsilon_advanced']:.4f}")

    # Round-by-round summary
    result = {
        "config": {
            "clients": clients,
            "rounds": rounds,
            "samples": samples,
            "features": features,
            "epochs": epochs,
            "lr": lr,
            "dp_epsilon": dp_epsilon,
            "aggregation": aggregation,
        },
        "evaluation": {
            "accuracy": eval_metrics["accuracy"],
            "precision": eval_metrics["precision"],
            "recall": eval_metrics["recall"],
            "f1": eval_metrics["f1"],
        },
        "round_history": [
            {
                "round": gm.round_num,
                "avg_loss": gm.metrics.get("avg_loss", 0.0),
                "num_clients": gm.metrics.get("num_clients", 0),
            }
            for gm in history
        ],
    }

    if output:
        with open(output, "w") as f:
            json.dump(result, f, indent=2)
        click.echo(f"\nResults saved to {output}")

    # Always output JSON to stdout for piping
    click.echo(json.dumps(result, indent=2))


@cli.command()
@click.argument("csv_path", type=click.Path(exists=True))
@click.option("--clients", default=5, show_default=True, help="Number of client partitions.")
@click.option("--method", default="iid", show_default=True,
              type=click.Choice(["iid", "non_iid", "quantity_skew"]),
              help="Partition method.")
@click.option("--alpha", default=0.5, show_default=True, help="Dirichlet alpha for non-IID.")
@click.option("--label-column", default="label", show_default=True, help="Label column name.")
@click.option("--seed", default=42, show_default=True, help="Random seed.")
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
def partition(
    csv_path: str,
    clients: int,
    method: str,
    alpha: float,
    label_column: str,
    seed: int,
    verbose: bool,
) -> None:
    """Partition a CSV dataset for federated learning simulation."""
    _setup_logging(verbose)

    click.echo(f"Loading {csv_path}")
    df = pd.read_csv(csv_path)

    if label_column not in df.columns:
        click.echo(f"Error: column '{label_column}' not found in CSV", err=True)
        raise SystemExit(1)

    y = df[label_column].values
    X = df.drop(columns=[label_column]).values.astype(float)

    click.echo(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

    partitioner = DataPartitioner(X, y, seed=seed)

    if method == "iid":
        parts = partitioner.iid_partition(clients)
    elif method == "non_iid":
        parts = partitioner.non_iid_partition(clients, alpha=alpha)
    else:
        parts = partitioner.quantity_skew(clients)

    # Report partition statistics
    result = {
        "source": csv_path,
        "method": method,
        "n_clients": clients,
        "partitions": [],
    }

    for i, (X_part, y_part) in enumerate(parts):
        unique, counts = np.unique(y_part, return_counts=True)
        dist = {str(int(u)): int(c) for u, c in zip(unique, counts)}
        info = {
            "client_id": f"client_{i}",
            "n_samples": len(y_part),
            "label_distribution": dist,
        }
        result["partitions"].append(info)
        click.echo(f"  Client {i}: {len(y_part)} samples, labels={dist}")

    click.echo(json.dumps(result, indent=2))
