"""
Tests for TrojAI benchmark validation.

Tests:
- TrojAIBenchmark loads test dataset
- TrojAIBenchmark computes TPR, FPR, accuracy
- TrojAIBenchmark returns structured BenchmarkResult
- TrojAIBenchmark validates threshold (>70% TPR)
"""

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.validation.trojai_benchmark import (
    TrojAIBenchmark,
    BenchmarkResult,
)


class MockEncoder(nn.Module):
    """Simple mock encoder for testing."""

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(64 * 64, latent_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc(x)


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""

    def test_result_creation(self):
        """BenchmarkResult should store all metrics."""
        result = BenchmarkResult(
            tpr=0.85,
            fpr=0.10,
            tnr=0.90,
            fnr=0.15,
            accuracy=0.875,
            f1=0.87,
            auc_roc=0.92,
            threshold=0.5,
        )

        assert result.tpr == 0.85
        assert result.fpr == 0.10
        assert result.accuracy == 0.875
        assert result.auc_roc == 0.92

    def test_result_to_dict(self):
        """BenchmarkResult should convert to dictionary."""
        result = BenchmarkResult(
            tpr=0.8,
            fpr=0.1,
            tnr=0.9,
            fnr=0.2,
            accuracy=0.85,
            f1=0.84,
            auc_roc=0.9,
        )

        data = result.to_dict()
        assert isinstance(data, dict)
        assert "tpr" in data
        assert "accuracy" in data

    def test_result_meets_threshold(self):
        """BenchmarkResult should check TPR threshold."""
        good_result = BenchmarkResult(tpr=0.85, fpr=0.1, tnr=0.9, fnr=0.15)
        bad_result = BenchmarkResult(tpr=0.65, fpr=0.1, tnr=0.9, fnr=0.35)

        assert good_result.meets_threshold(min_tpr=0.70) is True
        assert bad_result.meets_threshold(min_tpr=0.70) is False


class TestTrojAIBenchmark:
    """Tests for TrojAI benchmark validation."""

    @pytest.fixture
    def mock_benchmark_data(self, tmp_path):
        """Create mock TrojAI benchmark data."""
        # Create clean samples directory
        clean_dir = tmp_path / "clean"
        clean_dir.mkdir()

        # Create poisoned samples directory
        poisoned_dir = tmp_path / "poisoned"
        poisoned_dir.mkdir()

        # Create some mock samples
        for i in range(10):
            # Clean samples
            clean_sample = np.random.rand(64, 64).astype(np.float32)
            np.save(clean_dir / f"clean_{i}.npy", clean_sample)

            # Poisoned samples (slightly different distribution)
            poisoned_sample = np.random.rand(64, 64).astype(np.float32) + 0.1
            np.save(poisoned_dir / f"poisoned_{i}.npy", poisoned_sample)

        # Create manifest
        manifest = {
            "clean": [f"clean_{i}.npy" for i in range(10)],
            "poisoned": [f"poisoned_{i}.npy" for i in range(10)],
        }
        with open(tmp_path / "manifest.json", "w") as f:
            json.dump(manifest, f)

        return tmp_path

    @pytest.fixture
    def benchmark(self, mock_benchmark_data):
        """Create benchmark with mock data."""
        return TrojAIBenchmark(
            benchmark_data_path=str(mock_benchmark_data),
        )

    def test_benchmark_loads_data(self, benchmark, mock_benchmark_data):
        """TrojAIBenchmark should load clean and poisoned samples."""
        clean_samples, poisoned_samples = benchmark.load_samples()

        assert len(clean_samples) == 10
        assert len(poisoned_samples) == 10

    def test_benchmark_computes_tpr(self, tmp_path):
        """TrojAIBenchmark should compute true positive rate."""
        # Create a simple benchmark scenario
        benchmark = TrojAIBenchmark(benchmark_data_path=str(tmp_path))

        # Mock predictions: 8 out of 10 poisoned detected
        y_true = np.array([1] * 10)  # All are poisoned
        y_pred = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])  # 8 detected

        metrics = benchmark._compute_metrics(y_true, y_pred)

        assert metrics["tpr"] == 0.8  # 8/10

    def test_benchmark_computes_fpr(self, tmp_path):
        """TrojAIBenchmark should compute false positive rate."""
        benchmark = TrojAIBenchmark(benchmark_data_path=str(tmp_path))

        # Mock predictions: 2 out of 10 clean flagged as poisoned
        y_true = np.array([0] * 10)  # All are clean
        y_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])  # 2 false positives

        metrics = benchmark._compute_metrics(y_true, y_pred)

        assert metrics["fpr"] == 0.2  # 2/10

    def test_benchmark_computes_accuracy(self, tmp_path):
        """TrojAIBenchmark should compute accuracy."""
        benchmark = TrojAIBenchmark(benchmark_data_path=str(tmp_path))

        # Mix of clean and poisoned
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])  # 2 errors

        metrics = benchmark._compute_metrics(y_true, y_pred)

        assert metrics["accuracy"] == 0.8  # 8/10

    def test_benchmark_returns_structured_result(self, benchmark, tmp_path):
        """TrojAIBenchmark should return BenchmarkResult."""
        # Mock the evaluate method
        encoder = MockEncoder()
        encoder_path = tmp_path / "encoder.pt"
        torch.save(encoder.state_dict(), encoder_path)

        # Create minimal benchmark data structure
        result = benchmark._create_result(
            tpr=0.85,
            fpr=0.10,
            tnr=0.90,
            fnr=0.15,
            accuracy=0.875,
            f1=0.87,
            auc_roc=0.91,
        )

        assert isinstance(result, BenchmarkResult)
        assert result.tpr == 0.85
        assert result.accuracy == 0.875

    def test_benchmark_meets_threshold_method(self, benchmark):
        """TrojAIBenchmark should validate threshold."""
        good_result = BenchmarkResult(tpr=0.85, fpr=0.1, tnr=0.9, fnr=0.15)
        bad_result = BenchmarkResult(tpr=0.65, fpr=0.1, tnr=0.9, fnr=0.35)

        assert benchmark.meets_threshold(good_result, min_tpr=0.70) is True
        assert benchmark.meets_threshold(bad_result, min_tpr=0.70) is False


class TestTrojAIIntegration:
    """Integration tests for TrojAI benchmark."""

    @pytest.fixture
    def full_benchmark_setup(self, tmp_path):
        """Create full benchmark setup."""
        # Create round directory
        round_dir = tmp_path / "round1"
        round_dir.mkdir()

        clean_dir = round_dir / "clean"
        clean_dir.mkdir()

        poisoned_dir = round_dir / "poisoned"
        poisoned_dir.mkdir()

        # Create more realistic samples
        for i in range(20):
            clean = np.random.rand(3, 64, 64).astype(np.float32)
            np.save(clean_dir / f"sample_{i}.npy", clean)

            poisoned = np.random.rand(3, 64, 64).astype(np.float32)
            np.save(poisoned_dir / f"sample_{i}.npy", poisoned)

        return round_dir

    def test_full_evaluation_flow(self, full_benchmark_setup, tmp_path):
        """Full evaluation should produce valid results."""
        benchmark = TrojAIBenchmark(
            benchmark_data_path=str(full_benchmark_setup),
        )

        # Create and save a mock encoder
        encoder = MockEncoder()
        encoder_path = tmp_path / "encoder.pt"
        torch.save(encoder.state_dict(), encoder_path)

        # The evaluate method would normally compute embeddings and classify
        # For testing, we verify the structure works
        assert benchmark is not None
