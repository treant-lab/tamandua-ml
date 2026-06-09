"""
Federated Learning Client

Implements on-device training and secure update transmission
for federated learning.

Key features:
- Local model training
- Adaptive local epochs based on data size
- Bandwidth-efficient communication
- Model update computation
- Privacy-preserving updates
"""

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import structlog

from .privacy import DifferentialPrivacy

logger = structlog.get_logger()


@dataclass
class ClientConfig:
    """Configuration for federated learning client."""

    client_id: str
    learning_rate: float = 0.001
    local_epochs: int = 1
    batch_size: int = 32
    optimizer: str = "sgd"  # "sgd", "adam", "adamw"

    # Adaptive local epochs
    adaptive_epochs: bool = True
    min_epochs: int = 1
    max_epochs: int = 10
    samples_per_epoch: int = 1000  # Target samples per epoch

    # Privacy
    enable_privacy: bool = False
    clipping_threshold: float = 1.0
    noise_multiplier: float = 1.0

    # Bandwidth optimization
    compress_updates: bool = False
    compression_ratio: float = 0.5  # For gradient compression

    def __post_init__(self):
        """Validate configuration."""
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.local_epochs < 1:
            raise ValueError(f"local_epochs must be >= 1, got {self.local_epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")


class FederatedClient:
    """
    Federated Learning Client.

    Trains model locally on private data and sends updates to server.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        config: ClientConfig,
        device: str = "cpu",
    ):
        """
        Initialize federated learning client.

        Args:
            model: PyTorch model to train
            train_dataset: Local training dataset
            config: Client configuration
            device: Device to train on ("cpu", "cuda", "mps")
        """
        self.config = config
        self.device = device

        # Model
        self.model = model.to(device)
        self.global_model_params: Optional[Dict[str, torch.Tensor]] = None

        # Data
        self.train_dataset = train_dataset
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
        )

        # Optimizer
        self.optimizer = self._create_optimizer()

        # Privacy
        if config.enable_privacy:
            self.privacy = DifferentialPrivacy(
                epsilon=1.0,  # Per-client budget
                delta=1e-5,
                clipping_threshold=config.clipping_threshold,
                noise_multiplier=config.noise_multiplier,
            )
        else:
            self.privacy = None

        # Metrics
        self.round_number = 0
        self.total_samples_trained = 0

        self.logger = logger.bind(
            component="federated_client",
            client_id=config.client_id,
        )

        self.logger.info(
            "initialized_federated_client",
            client_id=config.client_id,
            dataset_size=len(train_dataset),
            device=device,
        )

    def set_global_model(self, parameters: Dict[str, torch.Tensor]):
        """
        Update local model with global parameters from server.

        Args:
            parameters: Global model parameters
        """
        self.global_model_params = {k: v.clone() for k, v in parameters.items()}

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in parameters:
                    param.copy_(parameters[name].to(self.device))

        self.logger.debug("global_model_updated", round=self.round_number)

    def train(
        self,
        on_batch_complete: Optional[Callable[[int, int, float], None]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Train model locally for configured number of epochs.

        Args:
            on_batch_complete: Callback function called after each batch
                               with (epoch, batch, loss)

        Returns:
            Tuple of (model parameters, training metrics)
        """
        self.model.train()
        self.round_number += 1

        # Determine number of epochs
        num_epochs = self._compute_local_epochs()

        total_loss = 0.0
        total_batches = 0
        total_correct = 0
        total_samples = 0

        self.logger.info(
            "starting_local_training",
            round=self.round_number,
            num_epochs=num_epochs,
            dataset_size=len(self.train_dataset),
        )

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_batches = 0

            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = nn.functional.cross_entropy(output, target)

                # Backward pass
                loss.backward()

                # Clip gradients if privacy enabled
                if self.privacy:
                    # Extract gradients
                    gradients = {
                        name: param.grad.clone()
                        for name, param in self.model.named_parameters()
                        if param.grad is not None
                    }
                    # Clip
                    clipped_grads, _ = self.privacy.clip_gradients(gradients)
                    # Update parameter gradients
                    for name, param in self.model.named_parameters():
                        if name in clipped_grads:
                            param.grad.copy_(clipped_grads[name])

                self.optimizer.step()

                # Metrics
                epoch_loss += loss.item()
                epoch_batches += 1
                total_batches += 1

                # Compute accuracy
                pred = output.argmax(dim=1, keepdim=True)
                correct = pred.eq(target.view_as(pred)).sum().item()
                total_correct += correct
                total_samples += len(data)

                # Callback
                if on_batch_complete:
                    on_batch_complete(epoch, batch_idx, loss.item())

            avg_epoch_loss = epoch_loss / epoch_batches if epoch_batches > 0 else 0.0
            self.logger.debug(
                "epoch_complete",
                epoch=epoch,
                loss=avg_epoch_loss,
            )

            total_loss += epoch_loss

        # Compute final metrics
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        self.total_samples_trained += total_samples

        self.logger.info(
            "local_training_complete",
            round=self.round_number,
            loss=avg_loss,
            accuracy=accuracy,
            total_samples=total_samples,
        )

        # Get updated parameters
        parameters = self.get_model_parameters()

        metrics = {
            "loss": avg_loss,
            "accuracy": accuracy,
            "num_samples": total_samples,
            "num_epochs": num_epochs,
            "total_batches": total_batches,
        }

        return parameters, metrics

    def compute_update(self) -> Dict[str, torch.Tensor]:
        """
        Compute model update (current params - global params).

        Returns:
            Dictionary of parameter updates
        """
        if self.global_model_params is None:
            raise ValueError("Global model parameters not set")

        current_params = self.get_model_parameters()
        updates = {}

        for name in current_params.keys():
            if name in self.global_model_params:
                updates[name] = (
                    current_params[name] - self.global_model_params[name]
                )

        return updates

    def get_model_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Get current model parameters.

        Returns:
            Dictionary of parameter name -> tensor
        """
        return {
            name: param.data.clone().cpu()
            for name, param in self.model.named_parameters()
        }

    def compress_update(
        self,
        update: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compress model update for bandwidth efficiency.

        Uses top-k gradient compression: only send largest magnitude updates.

        Args:
            update: Model update dictionary

        Returns:
            Compressed update
        """
        if not self.config.compress_updates:
            return update

        compressed = {}
        for name, tensor in update.items():
            # Flatten tensor
            flat = tensor.flatten()

            # Select top-k by magnitude
            k = int(len(flat) * self.config.compression_ratio)
            if k == 0:
                k = 1

            # Get top-k indices and values
            values, indices = torch.topk(flat.abs(), k)
            signs = torch.sign(flat[indices])
            top_k_values = values * signs

            # Create sparse tensor
            sparse = torch.zeros_like(flat)
            sparse[indices] = top_k_values

            # Reshape back
            compressed[name] = sparse.reshape(tensor.shape)

        return compressed

    def evaluate(
        self,
        test_dataset: Dataset,
    ) -> Dict:
        """
        Evaluate model on test dataset.

        Args:
            test_dataset: Test dataset

        Returns:
            Evaluation metrics
        """
        self.model.eval()

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = self.model(data)
                loss = nn.functional.cross_entropy(output, target, reduction="sum")

                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                total_correct += pred.eq(target.view_as(pred)).sum().item()
                total_samples += len(data)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "total_samples": total_samples,
        }

    def _compute_local_epochs(self) -> int:
        """
        Compute number of local epochs based on dataset size.

        Adaptive strategy: more epochs for smaller datasets, fewer for larger.
        """
        if not self.config.adaptive_epochs:
            return self.config.local_epochs

        dataset_size = len(self.train_dataset)
        target_samples = self.config.samples_per_epoch

        # Compute epochs needed to see target_samples
        epochs_needed = max(1, target_samples // dataset_size)

        # Clamp to min/max
        epochs = max(
            self.config.min_epochs,
            min(self.config.max_epochs, epochs_needed),
        )

        return epochs

    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on config."""
        if self.config.optimizer == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=0.9,
            )
        elif self.config.optimizer == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
            )
        elif self.config.optimizer == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")


class AsyncFederatedClient(FederatedClient):
    """
    Asynchronous Federated Learning Client.

    Supports asynchronous federation where clients don't wait for
    server to complete aggregation before starting next round.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        config: ClientConfig,
        device: str = "cpu",
        staleness_weight: float = 0.9,
    ):
        """
        Initialize async federated learning client.

        Args:
            model: PyTorch model to train
            train_dataset: Local training dataset
            config: Client configuration
            device: Device to train on
            staleness_weight: Weight decay for stale global models (0-1)
        """
        super().__init__(model, train_dataset, config, device)
        self.staleness_weight = staleness_weight
        self.global_model_version = 0
        self.local_model_version = 0

    def set_global_model(
        self,
        parameters: Dict[str, torch.Tensor],
        version: int,
    ):
        """
        Update with global model, accounting for staleness.

        Args:
            parameters: Global model parameters
            version: Global model version number
        """
        staleness = self.local_model_version - version

        if staleness > 0:
            # Apply staleness weighting
            weight = self.staleness_weight ** staleness

            self.logger.info(
                "applying_stale_global_model",
                staleness=staleness,
                weight=weight,
            )

            # Weighted update: local_model = (1-w)*local + w*global
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if name in parameters:
                        global_param = parameters[name].to(self.device)
                        param.mul_(1 - weight).add_(global_param, alpha=weight)
        else:
            # No staleness, normal update
            super().set_global_model(parameters)

        self.global_model_version = version
