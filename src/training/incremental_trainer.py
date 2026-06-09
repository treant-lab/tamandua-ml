"""
Incremental/Online Learning Trainer for Tamandua ML Models.

Implements:
- Stochastic Gradient Descent (SGD) for online updates
- Mini-batch updates
- Experience replay buffer integration
- Elastic Weight Consolidation (EWC) for catastrophic forgetting mitigation
- L2 regularization
- Model versioning and checkpointing
"""

import os
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import structlog

from .experience_replay import ExperienceReplayBuffer, ReplaySample
from .drift_handler import DriftHandler, DriftMetrics

logger = structlog.get_logger()


@dataclass
class IncrementalTrainingConfig:
    """Configuration for incremental training."""

    # Learning parameters
    learning_rate: float = 0.0001
    momentum: float = 0.9
    weight_decay: float = 0.0001  # L2 regularization

    # Mini-batch settings
    batch_size: int = 32
    accumulation_steps: int = 1

    # EWC parameters
    ewc_lambda: float = 0.4  # Importance of old task
    ewc_gamma: float = 0.9  # Fisher information decay

    # Replay settings
    replay_ratio: float = 0.3  # Ratio of replay samples in batch
    min_replay_samples: int = 100

    # Drift handling
    enable_drift_detection: bool = True
    drift_threshold: float = 0.3

    # Model versioning
    checkpoint_interval: int = 100  # Steps between checkpoints
    max_checkpoints: int = 10

    # Performance thresholds
    catastrophic_forgetting_threshold: float = 0.05  # 5% accuracy drop
    min_accuracy: float = 0.90


@dataclass
class IncrementalTrainingState:
    """Tracks state of incremental training."""

    model_version: str
    steps_trained: int = 0
    samples_seen: int = 0
    last_checkpoint: Optional[str] = None
    last_validation: Optional[datetime] = None

    # Performance tracking
    current_accuracy: float = 0.0
    baseline_accuracy: float = 0.0
    forgetting_measure: float = 0.0

    # EWC state
    fisher_information: Optional[Dict[str, torch.Tensor]] = None
    optimal_params: Optional[Dict[str, torch.Tensor]] = None

    # Drift metrics
    drift_detected: bool = False
    drift_score: float = 0.0

    # History
    training_history: List[Dict[str, Any]] = field(default_factory=list)


class IncrementalTrainer:
    """
    Incremental trainer for online learning.

    Supports:
    - SGD with mini-batch updates
    - Experience replay to prevent catastrophic forgetting
    - Elastic Weight Consolidation (EWC)
    - Drift detection and handling
    - Model versioning
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[IncrementalTrainingConfig] = None,
        replay_buffer: Optional[ExperienceReplayBuffer] = None,
        drift_handler: Optional[DriftHandler] = None,
        model_version: str = "v1.0.0",
        device: Optional[torch.device] = None,
    ):
        """
        Initialize incremental trainer.

        Args:
            model: PyTorch model to train
            config: Training configuration
            replay_buffer: Experience replay buffer
            drift_handler: Drift detection handler
            model_version: Version string for the model
            device: Device to train on
        """
        self.model = model
        self.config = config or IncrementalTrainingConfig()
        self.replay_buffer = replay_buffer or ExperienceReplayBuffer(max_size=10000)
        self.drift_handler = drift_handler or DriftHandler()
        self.model_version = model_version

        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model.to(self.device)

        # Optimizer with momentum
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
        )

        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()

        # Training state
        self.state = IncrementalTrainingState(
            model_version=model_version
        )

        # Gradient accumulation
        self.accumulated_gradients = 0

        logger.info(
            "Incremental trainer initialized",
            model_version=model_version,
            device=str(self.device),
            learning_rate=self.config.learning_rate,
            ewc_lambda=self.config.ewc_lambda,
        )

    def update(
        self,
        samples: List[Tuple[np.ndarray, int]],
        labels: Optional[List[int]] = None,
        validate: bool = False,
    ) -> Dict[str, Any]:
        """
        Perform incremental update on new samples.

        Args:
            samples: List of (data, label) tuples or just data if labels separate
            labels: Optional separate labels list
            validate: Whether to run validation after update

        Returns:
            Dict with training metrics
        """
        start_time = time.time()

        # Parse samples
        if labels is not None:
            data_list = samples
            labels_list = labels
        else:
            data_list = [s[0] for s in samples]
            labels_list = [s[1] for s in samples]

        # Add to replay buffer
        for data, label in zip(data_list, labels_list):
            self.replay_buffer.add(
                data=data,
                label=label,
                confidence=1.0,
                timestamp=datetime.now().isoformat(),
            )

        # Create mini-batches
        num_samples = len(data_list)
        indices = np.arange(num_samples)
        np.random.shuffle(indices)

        total_loss = 0.0
        num_batches = 0

        for i in range(0, num_samples, self.config.batch_size):
            batch_indices = indices[i:i + self.config.batch_size]

            # Get new samples
            batch_data = [data_list[idx] for idx in batch_indices]
            batch_labels = [labels_list[idx] for idx in batch_indices]

            # Mix with replay samples
            if self.replay_buffer.size() >= self.config.min_replay_samples:
                replay_size = int(len(batch_data) * self.config.replay_ratio)
                if replay_size > 0:
                    replay_samples = self.replay_buffer.sample(replay_size)
                    batch_data.extend([s.data for s in replay_samples])
                    batch_labels.extend([s.label for s in replay_samples])

            # Convert to tensors
            X = torch.tensor(np.array(batch_data), dtype=torch.float32, device=self.device)
            y = torch.tensor(batch_labels, dtype=torch.float32, device=self.device)

            # Forward pass
            outputs = self.model(X)
            if outputs.dim() > 1:
                outputs = outputs.squeeze(-1)

            # Compute loss
            loss = self.criterion(outputs, y)

            # Add EWC penalty if enabled
            if self.state.fisher_information is not None:
                ewc_loss = self._compute_ewc_loss()
                loss = loss + self.config.ewc_lambda * ewc_loss

            # Backward pass with gradient accumulation
            loss = loss / self.config.accumulation_steps
            loss.backward()

            self.accumulated_gradients += 1

            # Update weights when accumulated enough gradients
            if self.accumulated_gradients >= self.config.accumulation_steps:
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.accumulated_gradients = 0

            total_loss += loss.item() * self.config.accumulation_steps
            num_batches += 1

            self.state.steps_trained += 1

        # Final optimizer step if gradients remain
        if self.accumulated_gradients > 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.accumulated_gradients = 0

        self.state.samples_seen += num_samples
        avg_loss = total_loss / max(num_batches, 1)

        # Update drift metrics
        if self.config.enable_drift_detection:
            drift_metrics = self.drift_handler.update(data_list, labels_list)
            self.state.drift_detected = drift_metrics.is_drifting
            self.state.drift_score = drift_metrics.drift_score

        # Validation
        validation_metrics = {}
        if validate:
            validation_metrics = self._validate()
            self._check_catastrophic_forgetting(validation_metrics.get("accuracy", 0.0))

        # Checkpoint
        if self.state.steps_trained % self.config.checkpoint_interval == 0:
            self._save_checkpoint()

        # Record history
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "step": self.state.steps_trained,
            "samples_seen": self.state.samples_seen,
            "loss": avg_loss,
            "drift_detected": self.state.drift_detected,
            "drift_score": self.state.drift_score,
            "duration_ms": (time.time() - start_time) * 1000,
            **validation_metrics,
        }

        self.state.training_history.append(metrics)

        logger.info(
            "Incremental update completed",
            step=self.state.steps_trained,
            samples=num_samples,
            loss=round(avg_loss, 4),
            drift_detected=self.state.drift_detected,
        )

        return metrics

    def _compute_ewc_loss(self) -> torch.Tensor:
        """
        Compute Elastic Weight Consolidation loss.

        Penalizes changes to important parameters for previous tasks.
        """
        ewc_loss = 0.0

        for name, param in self.model.named_parameters():
            if name in self.state.fisher_information:
                fisher = self.state.fisher_information[name]
                optimal = self.state.optimal_params[name]

                # Penalty = Fisher * (param - optimal)^2
                ewc_loss += (fisher * (param - optimal) ** 2).sum()

        return ewc_loss

    def compute_fisher_information(
        self,
        dataloader: DataLoader,
        num_samples: int = 1000,
    ) -> None:
        """
        Compute Fisher Information Matrix for EWC.

        Args:
            dataloader: DataLoader with validation data
            num_samples: Number of samples to use for estimation
        """
        logger.info("Computing Fisher Information Matrix", num_samples=num_samples)

        self.model.eval()

        # Initialize Fisher information
        fisher_info = {}
        for name, param in self.model.named_parameters():
            fisher_info[name] = torch.zeros_like(param)

        # Store current optimal parameters
        optimal_params = {}
        for name, param in self.model.named_parameters():
            optimal_params[name] = param.data.clone()

        samples_processed = 0

        for batch_data, batch_labels in dataloader:
            if samples_processed >= num_samples:
                break

            batch_data = batch_data.to(self.device)
            batch_labels = batch_labels.to(self.device)

            self.model.zero_grad()

            outputs = self.model(batch_data)
            if outputs.dim() > 1:
                outputs = outputs.squeeze(-1)

            loss = self.criterion(outputs, batch_labels)
            loss.backward()

            # Accumulate squared gradients
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    fisher_info[name] += param.grad.data ** 2

            samples_processed += len(batch_data)

        # Average over samples
        for name in fisher_info:
            fisher_info[name] /= samples_processed

        # Update state (exponential moving average)
        if self.state.fisher_information is not None:
            for name in fisher_info:
                fisher_info[name] = (
                    self.config.ewc_gamma * self.state.fisher_information[name]
                    + (1 - self.config.ewc_gamma) * fisher_info[name]
                )

        self.state.fisher_information = fisher_info
        self.state.optimal_params = optimal_params

        self.model.train()

        logger.info("Fisher Information Matrix computed")

    def _validate(self) -> Dict[str, float]:
        """Run validation on replay buffer samples."""
        if self.replay_buffer.size() < 50:
            return {}

        self.model.eval()

        # Sample from replay buffer
        validation_samples = self.replay_buffer.sample(
            min(500, self.replay_buffer.size())
        )

        data = torch.tensor(
            np.array([s.data for s in validation_samples]),
            dtype=torch.float32,
            device=self.device,
        )
        labels = torch.tensor(
            [s.label for s in validation_samples],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            outputs = self.model(data)
            if outputs.dim() > 1:
                outputs = outputs.squeeze(-1)

            predictions = (torch.sigmoid(outputs) > 0.5).long()
            labels_int = labels.long()

            correct = (predictions == labels_int).sum().item()
            total = len(labels)

            accuracy = correct / total if total > 0 else 0.0

            # Calculate TP, FP, TN, FN
            tp = ((predictions == 1) & (labels_int == 1)).sum().item()
            fp = ((predictions == 1) & (labels_int == 0)).sum().item()
            tn = ((predictions == 0) & (labels_int == 0)).sum().item()
            fn = ((predictions == 0) & (labels_int == 1)).sum().item()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        self.model.train()

        self.state.current_accuracy = accuracy
        self.state.last_validation = datetime.now()

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    def _check_catastrophic_forgetting(self, current_accuracy: float) -> None:
        """
        Check for catastrophic forgetting.

        Args:
            current_accuracy: Current validation accuracy
        """
        if self.state.baseline_accuracy == 0.0:
            self.state.baseline_accuracy = current_accuracy
            return

        accuracy_drop = self.state.baseline_accuracy - current_accuracy
        self.state.forgetting_measure = accuracy_drop

        if accuracy_drop > self.config.catastrophic_forgetting_threshold:
            logger.warning(
                "Catastrophic forgetting detected",
                baseline_accuracy=self.state.baseline_accuracy,
                current_accuracy=current_accuracy,
                drop=accuracy_drop,
            )

            # Increase EWC regularization
            self.config.ewc_lambda = min(1.0, self.config.ewc_lambda * 1.5)

            logger.info("Increased EWC regularization", new_lambda=self.config.ewc_lambda)

    def _save_checkpoint(self) -> None:
        """Save model checkpoint."""
        checkpoint_dir = Path(f"models/incremental/{self.model_version}/checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_name = f"step_{self.state.steps_trained}.pt"
        checkpoint_path = checkpoint_dir / checkpoint_name

        checkpoint = {
            "step": self.state.steps_trained,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config.__dict__,
            "state": {
                "samples_seen": self.state.samples_seen,
                "current_accuracy": self.state.current_accuracy,
                "baseline_accuracy": self.state.baseline_accuracy,
                "forgetting_measure": self.state.forgetting_measure,
            },
            "fisher_information": self.state.fisher_information,
            "optimal_params": self.state.optimal_params,
        }

        torch.save(checkpoint, checkpoint_path)
        self.state.last_checkpoint = str(checkpoint_path)

        # Cleanup old checkpoints
        self._cleanup_checkpoints(checkpoint_dir)

        logger.info("Checkpoint saved", path=str(checkpoint_path))

    def _cleanup_checkpoints(self, checkpoint_dir: Path) -> None:
        """Remove old checkpoints."""
        checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))

        if len(checkpoints) > self.config.max_checkpoints:
            for old_checkpoint in checkpoints[:-self.config.max_checkpoints]:
                old_checkpoint.unlink()
                logger.debug("Removed old checkpoint", path=str(old_checkpoint))

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.state.steps_trained = checkpoint["step"]
        self.state.samples_seen = checkpoint["state"]["samples_seen"]
        self.state.current_accuracy = checkpoint["state"]["current_accuracy"]
        self.state.baseline_accuracy = checkpoint["state"]["baseline_accuracy"]
        self.state.forgetting_measure = checkpoint["state"]["forgetting_measure"]

        self.state.fisher_information = checkpoint.get("fisher_information")
        self.state.optimal_params = checkpoint.get("optimal_params")

        logger.info(
            "Checkpoint loaded",
            path=checkpoint_path,
            step=self.state.steps_trained,
        )

    def get_state(self) -> Dict[str, Any]:
        """Get current training state."""
        return {
            "model_version": self.state.model_version,
            "steps_trained": self.state.steps_trained,
            "samples_seen": self.state.samples_seen,
            "current_accuracy": self.state.current_accuracy,
            "baseline_accuracy": self.state.baseline_accuracy,
            "forgetting_measure": self.state.forgetting_measure,
            "drift_detected": self.state.drift_detected,
            "drift_score": self.state.drift_score,
            "last_checkpoint": self.state.last_checkpoint,
            "replay_buffer_size": self.replay_buffer.size(),
            "ewc_lambda": self.config.ewc_lambda,
        }

    def export_model(self, output_path: str) -> None:
        """
        Export trained model.

        Args:
            output_path: Path to save model
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        export_data = {
            "model_state_dict": self.model.state_dict(),
            "model_version": self.model_version,
            "training_state": self.get_state(),
            "config": self.config.__dict__,
        }

        torch.save(export_data, output_path)

        # Also save metadata
        metadata_path = output_path.replace(".pt", "_metadata.json")
        metadata = {
            "model_version": self.model_version,
            "steps_trained": self.state.steps_trained,
            "samples_seen": self.state.samples_seen,
            "accuracy": self.state.current_accuracy,
            "forgetting_measure": self.state.forgetting_measure,
            "exported_at": datetime.now().isoformat(),
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info("Model exported", path=output_path)
