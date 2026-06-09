"""
Model wrapper for ONNX export.

Wraps the Malware-SMELL model components into a single
forward pass suitable for ONNX export.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet


class MalwareSMELLONNXWrapper(nn.Module):
    """
    Wrapper that combines VGG-19 encoder and marker-based
    classification into a single ONNX-exportable module.

    The forward method:
    1. Encodes input image to latent space
    2. Computes Cauchy kernel distances to markers
    3. Returns class probabilities [benign, malicious, ...]
    """

    def __init__(
        self,
        encoder: VGG19Encoder,
        similarity_markers: torch.Tensor,
        dissimilarity_markers: torch.Tensor,
        num_classes: int = 8,
    ):
        """
        Initialize wrapper model.

        Args:
            encoder: Pre-trained VGG-19 encoder
            similarity_markers: Benign marker positions [num_sim, latent_dim]
            dissimilarity_markers: Malicious marker positions [num_dissim, latent_dim]
            num_classes: Number of output classes
        """
        super().__init__()
        self.encoder = encoder
        self.num_classes = num_classes

        # Register markers as buffers (included in ONNX graph)
        self.register_buffer("sim_markers", similarity_markers)
        self.register_buffer("dissim_markers", dissimilarity_markers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for ONNX export.

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Class probabilities [B, num_classes]
        """
        # Step 1: Encode to latent space [B, latent_dim]
        embedding = self.encoder(x)

        # Step 2: Cauchy kernel distances to similarity markers
        # sim_markers: [num_sim, latent_dim]
        # embedding: [B, latent_dim]
        sim_diff = embedding.unsqueeze(1) - self.sim_markers.unsqueeze(0)  # [B, num_sim, D]
        sim_dist = 1.0 / (1.0 + (sim_diff ** 2).sum(dim=2))  # [B, num_sim]
        sim_score = sim_dist.sum(dim=1, keepdim=True)  # [B, 1]

        # Step 3: Cauchy kernel distances to dissimilarity markers
        dissim_diff = embedding.unsqueeze(1) - self.dissim_markers.unsqueeze(0)
        dissim_dist = 1.0 / (1.0 + (dissim_diff ** 2).sum(dim=2))
        dissim_score = dissim_dist.sum(dim=1, keepdim=True)

        # Step 4: Normalize to probabilities
        total = sim_score + dissim_score + 1e-8
        benign_prob = sim_score / total  # [B, 1]
        malicious_prob = dissim_score / total  # [B, 1]

        # Step 5: Build output vector
        batch_size = x.size(0)
        if self.num_classes <= 2:
            # Binary classification
            output = torch.cat([benign_prob, malicious_prob], dim=1)
        else:
            # Multi-class: distribute malicious probability
            # Note: True family classification requires KNN which cannot
            # be exported to ONNX. This is a reasonable approximation.
            extra_classes = self.num_classes - 2
            per_class = malicious_prob / (extra_classes + 1)
            extra = per_class.expand(batch_size, extra_classes)
            output = torch.cat([benign_prob, per_class, extra], dim=1)

        return output

    @staticmethod
    def from_trained_model(
        model_dir: str,
        latent_dim: int = 256,
        num_sim_markers: int = 3,
        num_dissim_markers: int = 2,
        num_classes: int = 8,
        device: str = "cpu",
    ) -> "MalwareSMELLONNXWrapper":
        """
        Load trained model and create ONNX wrapper.

        Args:
            model_dir: Directory containing trained weights
            latent_dim: Latent space dimension
            num_sim_markers: Number of similarity markers
            num_dissim_markers: Number of dissimilarity markers
            num_classes: Number of output classes
            device: Device to load model on

        Returns:
            Wrapped model ready for ONNX export
        """
        from pathlib import Path

        model_path = Path(model_dir)

        # Load encoder
        encoder = VGG19Encoder(latent_dim=latent_dim, pretrained=True)

        encoder_weights = model_path / "encoder.pt"
        if encoder_weights.exists():
            state_dict = torch.load(encoder_weights, map_location=device)
            encoder.load_state_dict(state_dict)
            print(f"Loaded encoder weights from {encoder_weights}")
        else:
            print(f"WARNING: No encoder weights, using pretrained VGG-19")

        encoder.eval()
        encoder.to(device)

        # Load markers
        marker_set = MarkerSet(
            latent_dim=latent_dim,
            num_similarity=num_sim_markers,
            num_dissimilarity=num_dissim_markers,
        )

        markers_path = model_path / "markers.pkl"
        if markers_path.exists():
            marker_set.load(markers_path)
            print(f"Loaded markers from {markers_path}")
        else:
            print(f"WARNING: No markers found, using random initialization")
            marker_set.initialize_random()

        # Convert markers to tensors
        sim_markers = torch.from_numpy(
            np.array(marker_set.similarity_markers, dtype=np.float32)
        ).to(device)
        dissim_markers = torch.from_numpy(
            np.array(marker_set.dissimilarity_markers, dtype=np.float32)
        ).to(device)

        # Build wrapper
        wrapper = MalwareSMELLONNXWrapper(
            encoder=encoder,
            similarity_markers=sim_markers,
            dissimilarity_markers=dissim_markers,
            num_classes=num_classes,
        )
        wrapper.eval()

        return wrapper
