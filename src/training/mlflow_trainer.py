"""
MLflow-integrated training pipeline for Malware-SMELL.

Provides:
- Training with automatic MLflow logging
- Hyperparameter and metric tracking
- Artifact storage (model weights, markers)
- Nested runs for experiments
- Training comparison across runs

Usage:
    from src.training.mlflow_trainer import MLflowTrainer, TrainingConfig

    config = TrainingConfig(epochs=50, batch_size=32)
    trainer = MLflowTrainer(
        config=config,
        encoder=encoder,
        experiment_name="malware-smell-v2"
    )

    result = trainer.train(train_loader, val_loader)
    print(f"Run ID: {result.run_id}")
"""

import json
import logging
import os
import pickle
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError:
    mlflow = None
    MlflowClient = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training."""
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.0001
    early_stopping_patience: int = 10
    scheduler_patience: int = 5
    contrastive_margin: float = 1.0
    dataset_version: str = ""
    model_type: str = "malware-smell"
    latent_dim: int = 256
    image_size: int = 64
    device: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """Create from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__annotations__})


@dataclass
class TrainingRun:
    """Result of a training run."""
    run_id: str
    experiment_name: str
    metrics: Dict[str, float] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    status: str = "running"
    start_time: str = ""
    end_time: str = ""
    config: Optional[TrainingConfig] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "metrics": self.metrics,
            "artifacts": self.artifacts,
            "status": self.status,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "config": self.config.to_dict() if self.config else None,
        }


class ContrastiveLoss(nn.Module):
    """Contrastive loss for S-Space learning."""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute contrastive loss.

        Args:
            z1: First embeddings [B, d]
            z2: Second embeddings [B, d]
            labels: Pair labels [B], 0=same class, 1=different class
        """
        distances = torch.norm(z1 - z2, p=2, dim=1)

        # Same class: minimize distance
        same_loss = (1 - labels.float()) * distances ** 2

        # Different class: push apart up to margin
        diff_loss = labels.float() * torch.clamp(self.margin - distances, min=0) ** 2

        return torch.mean(same_loss + diff_loss)


class MLflowTrainer:
    """
    MLflow-integrated trainer for Malware-SMELL.

    Features:
    - Automatic hyperparameter logging
    - Per-epoch metric tracking
    - Artifact storage
    - Nested runs for experiments
    - Training history
    """

    def __init__(
        self,
        config: TrainingConfig,
        encoder: nn.Module,
        output_dir: str = "models/latest",
        experiment_name: str = "malware-smell",
        tracking_uri: Optional[str] = None,
    ):
        """
        Initialize the trainer.

        Args:
            config: Training configuration
            encoder: VGG19Encoder model
            output_dir: Directory for output artifacts
            experiment_name: MLflow experiment name
            tracking_uri: MLflow tracking server URI
        """
        self.config = config
        self.encoder = encoder
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        # Setup device
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

        self.encoder.to(self.device)

        # Setup MLflow
        if mlflow is not None:
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)

        # Training state
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        self.training_history: List[Dict] = []
        self.current_run_id: Optional[str] = None

        # Loss function
        self.criterion = ContrastiveLoss(margin=config.contrastive_margin)

        # Optimizer
        self.optimizer = optim.Adam(encoder.parameters(), lr=config.learning_rate)

        # Scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=config.scheduler_patience,
        )

        logger.info(f"Trainer initialized on {self.device}")

    def _log_params(self, config: TrainingConfig) -> None:
        """Log training parameters to MLflow."""
        if mlflow is not None:
            mlflow.log_params(config.to_dict())

    def _log_epoch_metrics(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        **extra_metrics,
    ) -> None:
        """Log epoch metrics to MLflow."""
        if mlflow is not None:
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("learning_rate", self.optimizer.param_groups[0]['lr'], step=epoch)

            for name, value in extra_metrics.items():
                mlflow.log_metric(name, value, step=epoch)

    def _log_artifact(self, path: str, artifact_path: Optional[str] = None) -> None:
        """Log an artifact to MLflow."""
        if mlflow is not None:
            mlflow.log_artifact(path, artifact_path)

    def _start_nested_run(self, run_name: str) -> Optional[str]:
        """Start a nested MLflow run."""
        if mlflow is not None:
            nested_run = mlflow.start_run(run_name=run_name, nested=True)
            return nested_run.info.run_id if nested_run else None
        return None

    def _create_pairs_batch(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create pairs from a batch for contrastive learning."""
        batch_size = len(images)

        if batch_size < 2:
            return images[:1], images[:1], torch.zeros(1)

        # Create pairs within the batch
        idx1 = torch.arange(0, batch_size - 1)
        idx2 = torch.arange(1, batch_size)

        pair_images1 = images[idx1]
        pair_images2 = images[idx2]

        # Label: 0 if same class, 1 if different
        pair_labels = (labels[idx1] != labels[idx2]).long()

        # Ensure 3 channels for VGG
        if pair_images1.shape[1] == 1:
            pair_images1 = pair_images1.repeat(1, 3, 1, 1)
            pair_images2 = pair_images2.repeat(1, 3, 1, 1)

        return pair_images1, pair_images2, pair_labels

    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """Train for one epoch."""
        self.encoder.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", leave=False)

        for batch in pbar:
            images, labels = batch

            images1, images2, pair_labels = self._create_pairs_batch(images, labels)

            images1 = images1.to(self.device)
            images2 = images2.to(self.device)
            pair_labels = pair_labels.to(self.device)

            self.optimizer.zero_grad()
            z1 = self.encoder(images1)
            z2 = self.encoder(images2)

            loss = self.criterion(z1, z2, pair_labels)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(num_batches, 1)

    def _validate_epoch(self, val_loader: DataLoader, epoch: int) -> float:
        """Validate the model."""
        self.encoder.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                images, labels = batch

                images1, images2, pair_labels = self._create_pairs_batch(images, labels)

                images1 = images1.to(self.device)
                images2 = images2.to(self.device)
                pair_labels = pair_labels.to(self.device)

                z1 = self.encoder(images1)
                z2 = self.encoder(images2)

                loss = self.criterion(z1, z2, pair_labels)
                total_loss += loss.item()
                num_batches += 1

        return total_loss / max(num_batches, 1)

    def _save_checkpoint(self, epoch: int, val_loss: float) -> List[str]:
        """Save model checkpoint and return artifact paths."""
        artifacts = []

        # Save encoder weights
        encoder_path = self.output_dir / "encoder.pt"
        torch.save(self.encoder.state_dict(), encoder_path)
        artifacts.append(str(encoder_path))

        # Save metadata
        metadata = {
            "epoch": epoch,
            "val_loss": val_loss,
            "config": self.config.to_dict(),
            "training_history": self.training_history,
            "saved_at": datetime.now().isoformat(),
        }

        metadata_path = self.output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        artifacts.append(str(metadata_path))

        # Save metrics for DVC
        metrics = {
            "val_loss": val_loss,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
        }

        metrics_path = self.output_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        artifacts.append(str(metrics_path))

        # Save loss curve for plotting
        loss_curve_path = self.output_dir / "loss_curve.csv"
        with open(loss_curve_path, 'w') as f:
            f.write("epoch,train_loss,val_loss\n")
            for entry in self.training_history:
                f.write(f"{entry['epoch']},{entry['train_loss']},{entry['val_loss']}\n")
        artifacts.append(str(loss_curve_path))

        logger.info(f"Saved checkpoint at epoch {epoch} (val_loss={val_loss:.4f})")
        return artifacts

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingRun:
        """
        Run the full training process.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader

        Returns:
            TrainingRun with results
        """
        start_time = datetime.now().isoformat()
        artifacts = []

        # Start MLflow run
        if mlflow is not None:
            run = mlflow.start_run()
            self.current_run_id = run.info.run_id
            self._log_params(self.config)
        else:
            self.current_run_id = f"local_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        logger.info(f"Starting training run: {self.current_run_id}")

        try:
            for epoch in range(1, self.config.epochs + 1):
                # Train epoch
                train_loss = self._train_epoch(train_loader, epoch)

                # Validate
                val_loss = self._validate_epoch(val_loader, epoch)

                # Learning rate scheduling
                self.scheduler.step(val_loss)

                # Record history
                self.training_history.append({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'lr': self.optimizer.param_groups[0]['lr']
                })

                # Log metrics
                self._log_epoch_metrics(epoch, train_loss, val_loss)

                logger.info(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

                # Check for improvement
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                    artifacts = self._save_checkpoint(epoch, val_loss)

                    # Log artifacts to MLflow
                    for artifact_path in artifacts:
                        self._log_artifact(artifact_path)
                else:
                    self.epochs_without_improvement += 1

                # Early stopping
                if self.epochs_without_improvement >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping after {epoch} epochs")
                    break

            status = "completed"

        except Exception as e:
            logger.error(f"Training failed: {e}")
            status = "failed"
            raise

        finally:
            if mlflow is not None:
                mlflow.end_run()

        end_time = datetime.now().isoformat()

        return TrainingRun(
            run_id=self.current_run_id,
            experiment_name=self.experiment_name,
            metrics={
                "best_val_loss": self.best_val_loss,
                "final_epoch": len(self.training_history),
            },
            artifacts=artifacts,
            status=status,
            start_time=start_time,
            end_time=end_time,
            config=self.config,
        )

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """
        Compare metrics across multiple runs.

        Args:
            run_ids: List of MLflow run IDs

        Returns:
            Comparison data
        """
        if MlflowClient is None:
            return {"error": "MLflow not available"}

        client = MlflowClient()
        comparison = {}

        for run_id in run_ids:
            try:
                run = client.get_run(run_id)
                comparison[run_id] = {
                    "metrics": run.data.metrics,
                    "params": run.data.params,
                    "status": run.info.status,
                }
            except Exception as e:
                comparison[run_id] = {"error": str(e)}

        return comparison


def create_trainer_from_yaml(
    config_path: str,
    encoder: nn.Module,
    **kwargs,
) -> MLflowTrainer:
    """
    Create trainer from YAML configuration.

    Args:
        config_path: Path to YAML config file
        encoder: Encoder model
        **kwargs: Additional arguments for MLflowTrainer

    Returns:
        Configured MLflowTrainer
    """
    import yaml

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    config = TrainingConfig.from_dict(config_dict)
    return MLflowTrainer(config=config, encoder=encoder, **kwargs)
