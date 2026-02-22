"""Tests for CLI interface."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from fedthreat.cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def sample_csv():
    """Create a temporary CSV file for partition tests."""
    np.random.seed(42)
    n = 100
    data = {
        f"f{i}": np.random.randn(n) for i in range(5)
    }
    data["label"] = np.random.randint(0, 2, n)
    df = pd.DataFrame(data)

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        df.to_csv(f, index=False)
        path = f.name

    yield path
    os.unlink(path)


class TestSimulateCommand:
    def test_basic_simulation(self, runner):
        result = runner.invoke(cli, [
            "simulate",
            "--clients", "3",
            "--rounds", "2",
            "--samples", "100",
            "--features", "5",
            "--epochs", "1",
            "--seed", "42",
        ])
        assert result.exit_code == 0
        assert "accuracy" in result.output

    def test_simulation_with_dp(self, runner):
        result = runner.invoke(cli, [
            "simulate",
            "--clients", "3",
            "--rounds", "2",
            "--samples", "100",
            "--dp-epsilon", "1.0",
            "--seed", "42",
        ])
        assert result.exit_code == 0
        assert "Privacy" in result.output

    def test_simulation_json_output(self, runner):
        result = runner.invoke(cli, [
            "simulate",
            "--clients", "2",
            "--rounds", "1",
            "--samples", "50",
            "--features", "5",
            "--epochs", "1",
            "--seed", "42",
        ])
        assert result.exit_code == 0
        # Should contain valid JSON somewhere in output
        lines = result.output.strip().split("\n")
        # Find the JSON block
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None
        json_str = "\n".join(lines[json_start:])
        data = json.loads(json_str)
        assert "config" in data
        assert "evaluation" in data

    def test_simulation_output_file(self, runner):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name

        try:
            result = runner.invoke(cli, [
                "simulate",
                "--clients", "2",
                "--rounds", "1",
                "--samples", "50",
                "--output", path,
                "--seed", "42",
            ])
            assert result.exit_code == 0
            with open(path) as f:
                data = json.load(f)
            assert "config" in data
        finally:
            os.unlink(path)

    def test_aggregation_options(self, runner):
        for agg in ["fedavg", "fedmedian", "trim_mean"]:
            result = runner.invoke(cli, [
                "simulate",
                "--clients", "3",
                "--rounds", "1",
                "--samples", "90",
                "--aggregation", agg,
                "--seed", "42",
            ])
            assert result.exit_code == 0, f"Failed for aggregation={agg}"


class TestPartitionCommand:
    def test_basic_partition(self, runner, sample_csv):
        result = runner.invoke(cli, [
            "partition",
            sample_csv,
            "--clients", "3",
            "--method", "iid",
        ])
        assert result.exit_code == 0
        assert "Client 0" in result.output

    def test_non_iid_partition(self, runner, sample_csv):
        result = runner.invoke(cli, [
            "partition",
            sample_csv,
            "--clients", "3",
            "--method", "non_iid",
            "--alpha", "0.5",
        ])
        assert result.exit_code == 0

    def test_quantity_skew_partition(self, runner, sample_csv):
        result = runner.invoke(cli, [
            "partition",
            sample_csv,
            "--clients", "3",
            "--method", "quantity_skew",
        ])
        assert result.exit_code == 0

    def test_missing_label_column(self, runner, sample_csv):
        result = runner.invoke(cli, [
            "partition",
            sample_csv,
            "--clients", "3",
            "--label-column", "nonexistent",
        ])
        assert result.exit_code == 1

    def test_nonexistent_file(self, runner):
        result = runner.invoke(cli, [
            "partition",
            "/tmp/nonexistent_file.csv",
            "--clients", "3",
        ])
        assert result.exit_code != 0


class TestVersionCommand:
    def test_version(self, runner):
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output
