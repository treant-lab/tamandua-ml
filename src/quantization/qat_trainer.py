"""
Quantization-Aware Training (QAT) for Tamandua ML models.

QAT inserts fake quantization operations during training to simulate
INT8 inference, allowing the model to learn quantization-robust parameters.

Best for:
- Maximum accuracy preservation
- Models where 2% degradation is too much
- Production deployments requiring optimal performance

Trade-offs:
- Requires retraining (5-10 epochs)
- More complex than post-training quantization
- Longer conversion time
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import structlog
import torch
import torch.nn as nn
import torch.optim as optim
from torch.quantization import (
    prepare_qat,
    convert,
    get_default_qat_qconfig,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.quantization.quantizer import QuantizationConfig

logger = structlog.get_logger()


class QATTrainer:
    """
    Quantization-Aware Training manager.

    Handles:
    1. Model preparation with fake quantization ops
    2. Fine-tuning with QAT
    3. Conversion to INT8
    4. Validation

    Usage:
        config = QuantizationConfig(qtype=QuantizationType.QAT)
        trainer = QATTrainer(model, config)
        quantized_model = trainer.train(train_loader, val_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        config: QuantizationConfig,
        device: str = "cuda",
    ):
        """
        Initialize QAT trainer.

        Args:
            model: FP32 model to quantize
            config: Quantization configuration
            device: Training device (cuda or cpu)
        """
        self.model = model
        self.config = config
        self.device = torch.device(device)

        # QAT requires model on device for training
        self.model = self.model.to(self.device)

        # Set quantization backend
        torch.backends.quantized.engine = config.backend

        self.prepared_model: Optional[nn.Module] = None
        self.quantized_model: Optional[nn.Module] = None

        logger.info(
            "QATTrainer initialized",
            device=device,
            backend=config.backend,
            epochs=config.qat_epochs,
        )

    def prepare(self) -> nn.Module:
        """
        Prepare model for QAT by inserting fake quantization ops.

        Returns:
            Model with fake quantization ops
        """
        logger.info("Preparing model for QAT")

        # Set model to train mode
        self.model.train()

        # Configure quantization
        qconfig = get_default_qat_qconfig(self.config.backend)
        self.model.qconfig = qconfig

        # Insert fake quantization ops
        prepared = prepare_qat(self.model, inplace=False)
        self.prepared_model = prepared.to(self.device)

        logger.info("Model prepared for QAT")
        return self.prepared_model

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        loss_fn: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> nn.Module:
        """
        Train model with quantization-aware training.

        Args:
            train_loader: Training data
            val_loader: Validation data (optional)
            num_epochs: Number of QAT epochs (default from config)
            learning_rate: Learning rate (default from config)
            loss_fn: Loss function (default: CrossEntropyLoss)
            optimizer: Optimizer (default: Adam)

        Returns:
            Quantized INT8 model
        """
        # Prepare model if not already done
        if self.prepared_model is None:
            self.prepare()

        num_epochs = num_epochs or self.config.qat_epochs
        learning_rate = learning_rate or self.config.qat_lr

        # Default loss and optimizer
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()
        if optimizer is None:
            optimizer = optim.Adam(
                self.prepared_model.parameters(),
                lr=learning_rate,
            )

        logger.info(
            "Starting QAT training",
            epochs=num_epochs,
            lr=learning_rate,
        )

        train_start = time.time()

        for epoch in range(num_epochs):
            epoch_start = time.time()

            # Training
            train_loss, train_acc = self._train_epoch(
                train_loader,
                loss_fn,
                optimizer,
            )

            # Validation
            if val_loader:
                val_loss, val_acc = self._validate_epoch(val_loader, loss_fn)
            else:
                val_loss, val_acc = 0.0, 0.0

            epoch_time = time.time() - epoch_start

            logger.info(
                "QAT epoch complete",
                epoch=epoch + 1,
                train_loss=round(train_loss, 4),
                train_acc=round(train_acc, 4),
                val_loss=round(val_loss, 4) if val_loader else None,
                val_acc=round(val_acc, 4) if val_loader else None,
                time_sec=round(epoch_time, 2),
            )

            # Disable observer and batch norm stats update after warmup
            if epoch >= 3:
                self.prepared_model.apply(torch.quantization.disable_observer)

            # Freeze batch norm stats after warmup
            if epoch >= 2:
                self.prepared_model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)

        train_time = time.time() - train_start

        logger.info(
            "QAT training complete",
            total_time_sec=round(train_time, 2),
        )

        # Convert to INT8
        self.quantized_model = self._convert_to_int8()

        return self.quantized_model

    def _train_epoch(
        self,
        train_loader: DataLoader,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> Tuple[float, float]:
        """
        Train for one epoch.

        Returns:
            (avg_loss, avg_accuracy)
        """
        self.prepared_model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc="Training", leave=False):
            # Handle different batch formats
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                inputs, labels = batch
            elif isinstance(batch, dict):
                inputs = batch.get("input", batch.get("image"))
                labels = batch.get("label", batch.get("target"))
            else:
                logger.warning("Unexpected batch format, skipping")
                continue

            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            optimizer.zero_grad()
            outputs = self.prepared_model(inputs)

            # Handle different output formats
            if outputs.dim() == 1:
                # Binary classification
                loss = loss_fn(outputs, labels.float())
                preds = (outputs > 0.5).long()
            else:
                # Multi-class classification
                loss = loss_fn(outputs, labels)
                preds = outputs.argmax(dim=1)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Statistics
            total_loss += loss.item()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(train_loader)
        avg_acc = correct / total if total > 0 else 0.0

        return avg_loss, avg_acc

    def _validate_epoch(
        self,
        val_loader: DataLoader,
        loss_fn: nn.Module,
    ) -> Tuple[float, float]:
        """
        Validate for one epoch.

        Returns:
            (avg_loss, avg_accuracy)
        """
        self.prepared_model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation", leave=False):
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    inputs, labels = batch
                elif isinstance(batch, dict):
                    inputs = batch.get("input", batch.get("image"))
                    labels = batch.get("label", batch.get("target"))
                else:
                    continue

                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                outputs = self.prepared_model(inputs)

                if outputs.dim() == 1:
                    loss = loss_fn(outputs, labels.float())
                    preds = (outputs > 0.5).long()
                else:
                    loss = loss_fn(outputs, labels)
                    preds = outputs.argmax(dim=1)

                total_loss += loss.item()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        avg_acc = correct / total if total > 0 else 0.0

        return avg_loss, avg_acc

    def _convert_to_int8(self) -> nn.Module:
        """
        Convert QAT model to INT8.

        Returns:
            INT8 quantized model
        """
        logger.info("Converting QAT model to INT8")

        # Move to CPU for conversion
        self.prepared_model.cpu()
        self.prepared_model.eval()

        # Convert fake quantization to real quantization
        quantized = convert(self.prepared_model, inplace=False)

        logger.info("Conversion to INT8 complete")
        return quantized

    def save(
        self,
        output_dir: Path,
        model_name: str = "qat_quantized_model",
    ) -> Dict[str, Path]:
        """
        Save QAT quantized model.

        Args:
            output_dir: Output directory
            model_name: Model name

        Returns:
            Dict of saved artifacts
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        artifacts = {}

        # Save INT8 model
        if self.quantized_model:
            int8_path = output_dir / f"{model_name}_int8.pt"
            torch.save(self.quantized_model.state_dict(), int8_path)
            artifacts["int8"] = int8_path
            logger.info("Saved INT8 model", path=str(int8_path))

        # Save QAT prepared model (can resume training)
        if self.prepared_model:
            qat_path = output_dir / f"{model_name}_qat.pt"
            torch.save(self.prepared_model.state_dict(), qat_path)
            artifacts["qat"] = qat_path
            logger.info("Saved QAT model", path=str(qat_path))

        return artifacts
