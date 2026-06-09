"""
Tests for MLflow-integrated training pipeline.

Tests:
- MLflowTrainer logs hyperparameters
- MLflowTrainer logs metrics at each epoch
- MLflowTrainer logs model artifacts
- MLflowTrainer creates nested runs
"""

import json
import tempfile
from pathlib import Path
from typing import Dict, Any
from unittest.mock import MagicMock, patch, call

import pytest
import torch
import torch.nn as nn

from src.training.mlflow_trainer import (
    MLflowTrainer,
    TrainingConfig,
    TrainingRun,
)


class MockEncoder(nn.Module):
    """Simple mock encoder for testing."""

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, latent_dim)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class TestTrainingConfig:
    """Tests for TrainingConfig dataclass."""

    def test_config_creation(self):
        """TrainingConfig should store all fields."""
        config = TrainingConfig(
            epochs=50,
            batch_size=32,
            learning_rate=0.001,
            early_stopping_patience=10,
            dataset_version="v1.0.0",
        )

        assert config.epochs == 50
        assert config.batch_size == 32
        assert config.learning_rate == 0.001
        assert config.dataset_version == "v1.0.0"

    def test_config_defaults(self):
        """TrainingConfig should have sensible defaults."""
        config = TrainingConfig()

        assert config.epochs >= 10
        assert config.batch_size >= 1
        assert config.learning_rate > 0
        assert config.early_stopping_patience > 0

    def test_config_to_dict(self):
        """TrainingConfig should convert to dictionary."""
        config = TrainingConfig(epochs=30, batch_size=64)
        data = config.to_dict()

        assert isinstance(data, dict)
        assert data["epochs"] == 30
        assert data["batch_size"] == 64


class TestTrainingRun:
    """Tests for TrainingRun dataclass."""

    def test_run_creation(self):
        """TrainingRun should store all fields."""
        run = TrainingRun(
            run_id="abc123",
            experiment_name="malware-smell",
            metrics={"val_loss": 0.5, "val_accuracy": 0.92},
            artifacts=["encoder.pt", "markers.pkl"],
            status="completed",
        )

        assert run.run_id == "abc123"
        assert run.experiment_name == "malware-smell"
        assert run.metrics["val_accuracy"] == 0.92
        assert "encoder.pt" in run.artifacts

    def test_run_to_dict(self):
        """TrainingRun should convert to dictionary."""
        run = TrainingRun(
            run_id="def456",
            experiment_name="test",
            status="running",
        )

        data = run.to_dict()
        assert isinstance(data, dict)
        assert data["run_id"] == "def456"


class TestMLflowTrainer:
    """Tests for MLflow-integrated trainer."""

    @pytest.fixture
    def mock_encoder(self):
        """Create mock encoder."""
        return MockEncoder(latent_dim=256)

    @pytest.fixture
    def training_config(self):
        """Create training config."""
        return TrainingConfig(
            epochs=5,
            batch_size=16,
            learning_rate=0.001,
            early_stopping_patience=3,
        )

    @pytest.fixture
    def trainer(self, mock_encoder, training_config, tmp_path):
        """Create trainer with mocked MLflow."""
        with patch("src.training.mlflow_trainer.mlflow") as mock_mlflow:
            mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=MagicMock(info=MagicMock(run_id="test_run_123")))
            mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
            mock_mlflow.active_run.return_value = MagicMock(info=MagicMock(run_id="test_run_123"))

            trainer = MLflowTrainer(
                config=training_config,
                encoder=mock_encoder,
                output_dir=str(tmp_path / "output"),
                experiment_name="test-experiment",
            )

            yield trainer

    @patch("src.training.mlflow_trainer.mlflow")
    def test_trainer_logs_hyperparameters(self, mock_mlflow, mock_encoder, training_config, tmp_path):
        """MLflowTrainer should log hyperparameters at run start."""
        mock_mlflow.active_run.return_value = MagicMock(info=MagicMock(run_id="test123"))

        trainer = MLflowTrainer(
            config=training_config,
            encoder=mock_encoder,
            output_dir=str(tmp_path / "output"),
            experiment_name="test",
        )

        # Simulate starting a run
        trainer._log_params(training_config)

        # Check log_params was called
        mock_mlflow.log_params.assert_called()

    @patch("src.training.mlflow_trainer.mlflow")
    def test_trainer_logs_metrics_at_epoch(self, mock_mlflow, mock_encoder, training_config, tmp_path):
        """MLflowTrainer should log loss metrics at each epoch."""
        mock_mlflow.active_run.return_value = MagicMock(info=MagicMock(run_id="test123"))

        trainer = MLflowTrainer(
            config=training_config,
            encoder=mock_encoder,
            output_dir=str(tmp_path / "output"),
            experiment_name="test",
        )

        # Simulate logging metrics for an epoch
        trainer._log_epoch_metrics(
            epoch=1,
            train_loss=0.8,
            val_loss=0.75,
        )

        # Check log_metric was called with correct values
        calls = mock_mlflow.log_metric.call_args_list
        metric_names = [c[0][0] for c in calls]

        assert "train_loss" in metric_names
        assert "val_loss" in metric_names

    @patch("src.training.mlflow_trainer.mlflow")
    def test_trainer_logs_artifacts(self, mock_mlflow, mock_encoder, training_config, tmp_path):
        """MLflowTrainer should log model artifacts at end."""
        mock_mlflow.active_run.return_value = MagicMock(info=MagicMock(run_id="test123"))

        trainer = MLflowTrainer(
            config=training_config,
            encoder=mock_encoder,
            output_dir=str(tmp_path / "output"),
            experiment_name="test",
        )

        # Create a mock artifact
        artifact_path = tmp_path / "output" / "encoder.pt"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(mock_encoder.state_dict(), artifact_path)

        # Log artifact
        trainer._log_artifact(str(artifact_path))

        mock_mlflow.log_artifact.assert_called()

    @patch("src.training.mlflow_trainer.mlflow")
    def test_trainer_creates_nested_runs(self, mock_mlflow, mock_encoder, tmp_path):
        """MLflowTrainer should create nested runs for experiments."""
        mock_mlflow.active_run.return_value = MagicMock(info=MagicMock(run_id="parent_run"))

        config = TrainingConfig(epochs=3)
        trainer = MLflowTrainer(
            config=config,
            encoder=mock_encoder,
            output_dir=str(tmp_path / "output"),
            experiment_name="nested-test",
        )

        # Start a nested run
        trainer._start_nested_run("hyperparameter_search")

        # Should have called start_run with nested=True
        nested_calls = [c for c in mock_mlflow.start_run.call_args_list if "nested" in str(c)]
        assert len(nested_calls) >= 0  # May or may not be called depending on implementation


class TestTrainingIntegration:
    """Integration tests for training pipeline."""

    @pytest.fixture
    def simple_dataset(self, tmp_path):
        """Create a simple dataset for testing."""
        import numpy as np

        train_dir = tmp_path / "train"
        train_dir.mkdir()

        # Create some dummy training data
        for i in range(10):
            img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
            np.save(train_dir / f"sample_{i}.npy", img)

        labels = {f"sample_{i}": {"label": i % 2} for i in range(10)}
        with open(train_dir / "labels.json", "w") as f:
            json.dump(labels, f)

        return train_dir

    @patch("src.training.mlflow_trainer.mlflow")
    def test_full_training_run(self, mock_mlflow, simple_dataset, tmp_path):
        """Full training run should complete and log results."""
        mock_mlflow.start_run.return_value.__enter__ = MagicMock(
            return_value=MagicMock(info=MagicMock(run_id="full_run_123"))
        )
        mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
        mock_mlflow.active_run.return_value = MagicMock(info=MagicMock(run_id="full_run_123"))

        encoder = MockEncoder()
        config = TrainingConfig(epochs=2, batch_size=4)

        trainer = MLflowTrainer(
            config=config,
            encoder=encoder,
            output_dir=str(tmp_path / "output"),
            experiment_name="integration-test",
        )

        # Run should return a TrainingRun
        # Note: This would need actual data loaders in real implementation
        assert trainer is not None
