"""
Variational Autoencoder (VAE) for anomaly-based malware detection.

VAE learns a compressed latent representation of benign software. Malware
samples that don't fit the learned distribution will have high reconstruction
errors and KL divergence, indicating they are anomalous.

Key advantages:
- Captures complex non-linear patterns
- Probabilistic representation (uncertainty)
- Detects subtle distribution shifts
- Interpretable latent space

Training: Benign samples only (goodware images)
Inference: Reconstruction loss + KL divergence as anomaly score
"""

import time
from pathlib import Path
from typing import Dict, Optional, Any, Tuple

import numpy as np
import structlog
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logger = structlog.get_logger()


class VAEEncoder(nn.Module):
    """
    Encoder network that maps binary images to latent distribution.

    Architecture:
    - Input: 64x64 grayscale image
    - Conv layers with batch norm and LeakyReLU
    - Output: mu and logvar for latent distribution
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)  # 32x32
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)  # 16x16
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)  # 8x8
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)  # 4x4
        self.bn4 = nn.BatchNorm2d(256)

        # Flatten: 256 * 4 * 4 = 4096
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution parameters.

        Args:
            x: Input images (batch_size, 1, 64, 64)

        Returns:
            (mu, logvar) tuple of latent distribution parameters
        """
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.2)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.2)
        x = F.leaky_relu(self.bn3(self.conv3(x)), 0.2)
        x = F.leaky_relu(self.bn4(self.conv4(x)), 0.2)

        x = x.view(x.size(0), -1)  # Flatten

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar


class VAEDecoder(nn.Module):
    """
    Decoder network that reconstructs images from latent codes.

    Architecture:
    - Input: latent vector (latent_dim,)
    - FC layer to reshape
    - Transposed conv layers to upsample
    - Output: 64x64 grayscale image
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        # Project and reshape
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)

        # Decoder: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.deconv1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(128)

        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(32)

        self.deconv4 = nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to image.

        Args:
            z: Latent vectors (batch_size, latent_dim)

        Returns:
            Reconstructed images (batch_size, 1, 64, 64)
        """
        x = self.fc(z)
        x = x.view(x.size(0), 256, 4, 4)

        x = F.leaky_relu(self.bn1(self.deconv1(x)), 0.2)
        x = F.leaky_relu(self.bn2(self.deconv2(x)), 0.2)
        x = F.leaky_relu(self.bn3(self.deconv3(x)), 0.2)
        x = torch.sigmoid(self.deconv4(x))

        return x


class VAE(nn.Module):
    """Full VAE model combining encoder and decoder."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + sigma * epsilon.

        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution

        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.

        Args:
            x: Input images (batch_size, 1, 64, 64)

        Returns:
            (reconstructed, mu, logvar) tuple
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decoder(z)
        return reconstructed, mu, logvar


class VAEDetector:
    """
    VAE-based anomaly detector for malware detection.

    Trains on benign binary images and detects malware as anomalies
    with high reconstruction error and KL divergence.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        device: str = "auto",
        learning_rate: float = 1e-3,
        beta: float = 1.0,
    ):
        """
        Initialize VAE detector.

        Args:
            latent_dim: Dimension of latent space
            device: Device for computation (auto, cuda, cpu)
            learning_rate: Learning rate for training
            beta: Weight for KL divergence loss (beta-VAE)
        """
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.beta = beta

        # Determine device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize model
        self.model = VAE(latent_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        self.training_samples: int = 0
        self.training_time: float = 0.0
        self.is_fitted: bool = False
        self.train_loss_history: list = []

        # Statistics for normalization
        self.recon_loss_mean: float = 0.0
        self.recon_loss_std: float = 1.0
        self.kl_loss_mean: float = 0.0
        self.kl_loss_std: float = 1.0

        logger.info(
            "VAE detector initialized",
            latent_dim=latent_dim,
            device=str(self.device),
            learning_rate=learning_rate,
            beta=beta,
        )

    def train(
        self,
        images: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        validation_split: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Train VAE on benign binary images.

        Args:
            images: Binary images (n_samples, 64, 64) from goodware
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data for validation

        Returns:
            Training statistics dict
        """
        if images.ndim != 3:
            raise ValueError(f"Expected 3D images (N, 64, 64), got shape {images.shape}")

        start_time = time.time()
        n_samples = len(images)

        logger.info(
            "Training VAE",
            n_samples=n_samples,
            epochs=epochs,
            batch_size=batch_size,
        )

        # Split into train/validation
        n_val = int(n_samples * validation_split)
        n_train = n_samples - n_val

        indices = np.random.permutation(n_samples)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]

        # Convert to tensors
        images_tensor = torch.from_numpy(images).float().unsqueeze(1)  # Add channel dim
        train_images = images_tensor[train_indices].to(self.device)
        val_images = images_tensor[val_indices].to(self.device) if n_val > 0 else None

        # Create data loader
        train_dataset = TensorDataset(train_images)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )

        # Training loop
        self.model.train()
        self.train_loss_history = []

        for epoch in range(epochs):
            epoch_losses = []

            for batch in train_loader:
                images_batch = batch[0]

                # Forward pass
                reconstructed, mu, logvar = self.model(images_batch)

                # Compute loss
                recon_loss = F.mse_loss(reconstructed, images_batch, reduction="sum")
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

                loss = recon_loss + self.beta * kl_loss

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_losses.append(loss.item() / len(images_batch))

            avg_loss = np.mean(epoch_losses)
            self.train_loss_history.append(avg_loss)

            # Validation
            if val_images is not None and (epoch + 1) % 10 == 0:
                val_loss = self._compute_validation_loss(val_images)
                logger.info(
                    "VAE training progress",
                    epoch=epoch + 1,
                    train_loss=round(avg_loss, 4),
                    val_loss=round(val_loss, 4),
                )
            elif (epoch + 1) % 10 == 0:
                logger.info(
                    "VAE training progress",
                    epoch=epoch + 1,
                    train_loss=round(avg_loss, 4),
                )

        self.training_samples = n_samples
        self.training_time = time.time() - start_time
        self.is_fitted = True

        # Compute statistics on training data for normalization
        self._compute_normalization_stats(train_images)

        stats = {
            "n_samples": n_samples,
            "n_train": n_train,
            "n_val": n_val,
            "epochs": epochs,
            "batch_size": batch_size,
            "latent_dim": self.latent_dim,
            "beta": self.beta,
            "training_time_seconds": round(self.training_time, 2),
            "final_loss": round(self.train_loss_history[-1], 4),
            "recon_loss_mean": round(self.recon_loss_mean, 4),
            "recon_loss_std": round(self.recon_loss_std, 4),
            "kl_loss_mean": round(self.kl_loss_mean, 4),
            "kl_loss_std": round(self.kl_loss_std, 4),
        }

        logger.info("VAE training completed", **stats)

        return stats

    def predict(self, images: np.ndarray) -> Dict[str, Any]:
        """
        Predict anomaly score for images.

        Args:
            images: Binary images (n_samples, 64, 64) or single (64, 64)

        Returns:
            Dict with prediction, anomaly_score, and details
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call train() first.")

        # Handle single image
        single_image = False
        if images.ndim == 2:
            images = images[np.newaxis, :]
            single_image = True

        start_time = time.time()

        # Convert to tensor
        images_tensor = torch.from_numpy(images).float().unsqueeze(1).to(self.device)

        # Forward pass
        self.model.eval()
        with torch.no_grad():
            reconstructed, mu, logvar = self.model(images_tensor)

            # Compute losses per sample
            recon_losses = F.mse_loss(
                reconstructed, images_tensor, reduction="none"
            ).view(len(images), -1).mean(dim=1)

            kl_losses = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(), dim=1
            ) / images_tensor.size(0)

            # Normalize losses
            recon_scores = (recon_losses.cpu().numpy() - self.recon_loss_mean) / (
                self.recon_loss_std + 1e-8
            )
            kl_scores = (kl_losses.cpu().numpy() - self.kl_loss_mean) / (
                self.kl_loss_std + 1e-8
            )

            # Combined anomaly score (weighted average, normalized to [0, 1])
            anomaly_scores = 0.7 * recon_scores + 0.3 * kl_scores
            anomaly_scores = 1.0 / (1.0 + np.exp(-anomaly_scores))  # Sigmoid

        latency_ms = (time.time() - start_time) * 1000

        # Single image result
        if single_image:
            anomaly_score = float(anomaly_scores[0])

            if anomaly_score >= 0.7:
                prediction = "malicious"
                confidence = anomaly_score
            elif anomaly_score >= 0.5:
                prediction = "suspicious"
                confidence = anomaly_score
            else:
                prediction = "benign"
                confidence = 1.0 - anomaly_score

            return {
                "prediction": prediction,
                "anomaly_score": anomaly_score,
                "confidence": confidence,
                "reconstruction_loss": float(recon_losses[0]),
                "kl_divergence": float(kl_losses[0]),
                "latency_ms": latency_ms,
            }

        # Batch results
        results = []
        for i in range(len(images)):
            anomaly_score = float(anomaly_scores[i])

            if anomaly_score >= 0.7:
                prediction = "malicious"
                confidence = anomaly_score
            elif anomaly_score >= 0.5:
                prediction = "suspicious"
                confidence = anomaly_score
            else:
                prediction = "benign"
                confidence = 1.0 - anomaly_score

            results.append({
                "prediction": prediction,
                "anomaly_score": anomaly_score,
                "confidence": confidence,
                "reconstruction_loss": float(recon_losses[i]),
                "kl_divergence": float(kl_losses[i]),
            })

        return {
            "predictions": results,
            "latency_ms": latency_ms,
        }

    def save(self, path: Path) -> None:
        """Save VAE model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        model_file = path / "vae_detector.pt"

        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "latent_dim": self.latent_dim,
            "learning_rate": self.learning_rate,
            "beta": self.beta,
            "training_samples": self.training_samples,
            "training_time": self.training_time,
            "is_fitted": self.is_fitted,
            "train_loss_history": self.train_loss_history,
            "recon_loss_mean": self.recon_loss_mean,
            "recon_loss_std": self.recon_loss_std,
            "kl_loss_mean": self.kl_loss_mean,
            "kl_loss_std": self.kl_loss_std,
        }

        torch.save(state, model_file)

        logger.info(
            "VAE model saved",
            path=str(model_file),
            size_bytes=model_file.stat().st_size,
        )

    def load(self, path: Path) -> None:
        """Load VAE model from disk."""
        path = Path(path)
        model_file = path / "vae_detector.pt"

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        state = torch.load(model_file, map_location=self.device)

        self.latent_dim = state["latent_dim"]
        self.learning_rate = state["learning_rate"]
        self.beta = state["beta"]
        self.training_samples = state["training_samples"]
        self.training_time = state["training_time"]
        self.is_fitted = state["is_fitted"]
        self.train_loss_history = state["train_loss_history"]
        self.recon_loss_mean = state["recon_loss_mean"]
        self.recon_loss_std = state["recon_loss_std"]
        self.kl_loss_mean = state["kl_loss_mean"]
        self.kl_loss_std = state["kl_loss_std"]

        # Recreate model
        self.model = VAE(self.latent_dim).to(self.device)
        self.model.load_state_dict(state["model_state_dict"])

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
        )
        self.optimizer.load_state_dict(state["optimizer_state_dict"])

        logger.info(
            "VAE model loaded",
            path=str(model_file),
            training_samples=self.training_samples,
        )

    def _compute_validation_loss(self, val_images: torch.Tensor) -> float:
        """Compute validation loss."""
        self.model.eval()
        with torch.no_grad():
            reconstructed, mu, logvar = self.model(val_images)
            recon_loss = F.mse_loss(reconstructed, val_images, reduction="sum")
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + self.beta * kl_loss
            return loss.item() / len(val_images)

    def _compute_normalization_stats(self, images: torch.Tensor) -> None:
        """Compute mean and std of losses for normalization."""
        self.model.eval()
        with torch.no_grad():
            reconstructed, mu, logvar = self.model(images)

            recon_losses = F.mse_loss(
                reconstructed, images, reduction="none"
            ).view(len(images), -1).mean(dim=1)

            kl_losses = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(), dim=1
            ) / images.size(0)

            self.recon_loss_mean = float(recon_losses.mean())
            self.recon_loss_std = float(recon_losses.std())
            self.kl_loss_mean = float(kl_losses.mean())
            self.kl_loss_std = float(kl_losses.std())
