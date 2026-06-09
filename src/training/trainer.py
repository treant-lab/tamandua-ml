#!/usr/bin/env python3
"""
Trainer class for Malware-SMELL model.

Implements the training loop with:
- Contrastive loss for S-Space learning
- Early stopping
- Checkpoint saving
- Learning rate scheduling
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for S-Space learning.

    Minimizes distance between embeddings of same-class pairs
    and maximizes distance (up to margin) for different-class pairs.
    """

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


class SSpaceLoss(nn.Module):
    """
    S-Space loss combining cross-entropy in S-Space and contrastive regularization.
    """

    def __init__(
        self,
        similarity_markers: torch.Tensor,
        dissimilarity_markers: torch.Tensor,
        contrastive_weight: float = 0.1,
        contrastive_margin: float = 1.0,
    ):
        super().__init__()
        self.register_buffer('similarity_markers', similarity_markers)
        self.register_buffer('dissimilarity_markers', dissimilarity_markers)
        self.contrastive_weight = contrastive_weight
        self.contrastive_loss = ContrastiveLoss(margin=contrastive_margin)

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute combined S-Space loss.

        Args:
            z1: First embeddings [B, d]
            z2: Second embeddings [B, d]
            labels: Pair labels [B], 0=similar (same class), 1=dissimilar
        """
        # Compute S-vectors
        s_vectors = torch.abs(z1 - z2)

        # Cross-entropy loss in S-Space
        ce_loss = self._cross_entropy_loss(s_vectors, labels)

        # Contrastive loss in latent space
        contrastive_loss = self.contrastive_loss(z1, z2, labels)

        return ce_loss + self.contrastive_weight * contrastive_loss

    def _cross_entropy_loss(
        self,
        s_vectors: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy loss using Cauchy-based probabilities."""
        batch_size = s_vectors.shape[0]
        total_loss = 0.0

        for i in range(batch_size):
            s_vec = s_vectors[i]
            label = labels[i]

            # Compute Cauchy similarities to markers
            sim_dists = torch.sum((s_vec.unsqueeze(0) - self.similarity_markers) ** 2, dim=1)
            dissim_dists = torch.sum((s_vec.unsqueeze(0) - self.dissimilarity_markers) ** 2, dim=1)

            sim_scores = torch.sum(1.0 / (1.0 + sim_dists))
            dissim_scores = torch.sum(1.0 / (1.0 + dissim_dists))

            total = sim_scores + dissim_scores
            q_plus = sim_scores / total  # P(similar)
            q_minus = dissim_scores / total  # P(dissimilar)

            # Cross-entropy: -log(P(correct class))
            if label == 0:  # Similar pair
                loss = -torch.log(q_plus + 1e-8)
            else:  # Dissimilar pair
                loss = -torch.log(q_minus + 1e-8)

            total_loss += loss

        return total_loss / batch_size


class Trainer:
    """
    Trainer for Malware-SMELL model.

    Supports:
    - Contrastive and S-Space loss
    - Early stopping
    - Checkpoint saving/loading
    - Learning rate scheduling
    """

    def __init__(
        self,
        encoder: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        learning_rate: float = 0.0001,
        epochs: int = 50,
        device: Optional[torch.device] = None,
        model_save_path: str = "models/encoder.pt",
        markers_save_path: str = "models/markers.pkl",
        early_stopping_patience: int = 10,
        scheduler_patience: int = 5,
        contrastive_margin: float = 1.0,
        similarity_markers: Optional[np.ndarray] = None,
        dissimilarity_markers: Optional[np.ndarray] = None,
    ):
        """
        Initialize trainer.

        Args:
            encoder: VGG19Encoder model
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Initial learning rate
            epochs: Maximum number of epochs
            device: Device to train on (auto-detected if None)
            model_save_path: Path to save best model
            markers_save_path: Path to save markers
            early_stopping_patience: Epochs without improvement before stopping
            scheduler_patience: Epochs without improvement before reducing LR
            contrastive_margin: Margin for contrastive loss
            similarity_markers: Initial similarity markers [w, d]
            dissimilarity_markers: Initial dissimilarity markers [k, d]
        """
        self.encoder = encoder
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.model_save_path = model_save_path
        self.markers_save_path = markers_save_path
        self.early_stopping_patience = early_stopping_patience

        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.encoder.to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(encoder.parameters(), lr=learning_rate)

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=scheduler_patience,
            verbose=True
        )

        # Loss function
        if similarity_markers is not None and dissimilarity_markers is not None:
            sim_markers = torch.tensor(similarity_markers, dtype=torch.float32, device=self.device)
            dissim_markers = torch.tensor(dissimilarity_markers, dtype=torch.float32, device=self.device)
            self.criterion = SSpaceLoss(
                similarity_markers=sim_markers,
                dissimilarity_markers=dissim_markers,
                contrastive_margin=contrastive_margin,
            ).to(self.device)
        else:
            self.criterion = ContrastiveLoss(margin=contrastive_margin)

        # Training state
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        self.training_history = []

        # Ensure save directories exist
        os.makedirs(os.path.dirname(model_save_path) or '.', exist_ok=True)

        logger.info(f"Trainer initialized on {self.device}")

    def train(self) -> Dict[str, Any]:
        """
        Run the full training process.

        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Starting training for {self.epochs} epochs...")

        for epoch in range(1, self.epochs + 1):
            # Train epoch
            train_loss = self._train_epoch(epoch)

            # Validate
            val_loss = self._validate(epoch)

            # Learning rate scheduling
            self.scheduler.step(val_loss)

            # Record history
            self.training_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'lr': self.optimizer.param_groups[0]['lr']
            })

            # Check for improvement
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self.save_checkpoint(epoch, val_loss)
                logger.info(f"  -> New best model (val_loss={val_loss:.4f})")
            else:
                self.epochs_without_improvement += 1

            # Early stopping
            if self.epochs_without_improvement >= self.early_stopping_patience:
                logger.info(f"Early stopping after {epoch} epochs")
                break

        return {
            'best_val_loss': self.best_val_loss,
            'final_epoch': epoch,
            'history': self.training_history
        }

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.encoder.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]", leave=False)

        for batch in pbar:
            # Create pairs from batch
            images1, images2, pair_labels = self._create_pairs_batch(batch)

            if images1 is None:
                continue

            images1 = images1.to(self.device)
            images2 = images2.to(self.device)
            pair_labels = pair_labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            z1 = self.encoder(images1)
            z2 = self.encoder(images2)

            # Compute loss
            loss = self.criterion(z1, z2, pair_labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"Epoch {epoch} Train Loss: {avg_loss:.4f}")
        return avg_loss

    def _validate(self, epoch: int) -> float:
        """Validate the model."""
        self.encoder.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                images1, images2, pair_labels = self._create_pairs_batch(batch)

                if images1 is None:
                    continue

                images1 = images1.to(self.device)
                images2 = images2.to(self.device)
                pair_labels = pair_labels.to(self.device)

                z1 = self.encoder(images1)
                z2 = self.encoder(images2)

                loss = self.criterion(z1, z2, pair_labels)
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"Epoch {epoch} Val Loss: {avg_loss:.4f}")
        return avg_loss

    def _create_pairs_batch(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Create pairs from a batch for contrastive learning.

        Creates adjacent pairs and labels them as same/different class.
        """
        images, labels = batch
        batch_size = len(images)

        if batch_size < 2:
            return None, None, None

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

    def save_checkpoint(self, epoch: int, val_loss: float) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
        }
        torch.save(checkpoint, self.model_save_path)
        logger.info(f"Saved checkpoint to {self.model_save_path}")

        # Also save just the model weights for inference
        weights_path = self.model_save_path.replace('.pt', '_weights.pt')
        torch.save(self.encoder.state_dict(), weights_path)

    def load_checkpoint(self, path: Optional[str] = None) -> int:
        """
        Load model checkpoint.

        Returns:
            Starting epoch number
        """
        load_path = path or self.model_save_path

        if os.path.exists(load_path):
            checkpoint = torch.load(load_path, map_location=self.device)
            self.encoder.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.best_val_loss = checkpoint.get('val_loss', float('inf'))
            epoch = checkpoint.get('epoch', 0)
            logger.info(f"Loaded checkpoint from {load_path} (epoch {epoch})")
            return epoch
        else:
            logger.warning(f"No checkpoint found at {load_path}")
            return 0


def create_trainer_from_config(
    encoder: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any],
    markers: Optional[Any] = None,
) -> Trainer:
    """
    Create a Trainer instance from configuration dictionary.

    Args:
        encoder: VGG19Encoder model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration dictionary
        markers: Optional MarkerSet for S-Space loss

    Returns:
        Configured Trainer instance
    """
    sim_markers = None
    dissim_markers = None

    if markers is not None:
        sim_markers = markers.similarity_markers
        dissim_markers = markers.dissimilarity_markers

    return Trainer(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config.get('learning_rate', 0.0001),
        epochs=config.get('epochs', 50),
        model_save_path=config.get('model_save_path', 'models/encoder.pt'),
        markers_save_path=config.get('markers_save_path', 'models/markers.pkl'),
        early_stopping_patience=config.get('early_stopping_patience', 10),
        scheduler_patience=config.get('scheduler_patience', 5),
        contrastive_margin=config.get('contrastive_margin', 1.0),
        similarity_markers=sim_markers,
        dissimilarity_markers=dissim_markers,
    )
