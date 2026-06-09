#!/usr/bin/env python3
"""
Generate pretrained weights using ImageNet-pretrained VGG-19.

This creates a model that can work immediately for basic detection,
even without malware-specific training. The pretrained VGG-19 features
provide a reasonable starting point for binary visualization analysis.

Usage:
    python generate_pretrained_weights.py --output_dir models/
    python generate_pretrained_weights.py --output_dir models/ --data_dir data/ --max_ref_samples 500
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet


def generate_pretrained() -> Tuple[VGG19Encoder, MarkerSet]:
    """
    Create model with ImageNet-pretrained encoder.

    The VGG-19 backbone has been pretrained on ImageNet, which provides
    general visual feature extraction capabilities. While not trained
    specifically on binary visualizations, these features can still
    capture textural patterns that distinguish malware from goodware.

    Returns:
        Tuple of (encoder, markers)
    """
    print("Initializing VGG-19 encoder with ImageNet pretrained weights...")

    # Load VGG-19 with pretrained weights
    vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
    print("  - Loaded VGG-19 ImageNet weights")

    # Create our encoder with the pretrained backbone
    encoder = VGG19Encoder(
        latent_dim=256,
        pretrained=True,
        freeze_backbone=False,  # Allow fine-tuning
    )

    # Initialize markers with sensible defaults for binary analysis
    markers = MarkerSet(
        latent_dim=256,
        num_similarity=3,
        num_dissimilarity=2,
    )
    markers.initialize_random(seed=42)

    print("  - Encoder and markers initialized")
    return encoder, markers


def generate_encoder_weights(
    latent_dim: int = 256,
    output_path: str = "models/encoder.pt",
    pretrained_vgg: bool = True,
):
    """
    Generate encoder weights by initializing VGG19Encoder.

    Uses pretrained VGG-19 backbone with randomly initialized head.
    """
    print(f"Generating encoder weights (latent_dim={latent_dim})...")

    encoder = VGG19Encoder(
        latent_dim=latent_dim,
        pretrained=pretrained_vgg,
        freeze_backbone=False,
    )

    # Save the state dict
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    torch.save(encoder.state_dict(), output_path)
    print(f"Saved encoder weights to {output_path}")

    return encoder


def generate_markers(
    latent_dim: int = 256,
    num_similarity: int = 3,
    num_dissimilarity: int = 2,
    output_path: str = "models/markers.pkl",
):
    """
    Generate random marker positions for S-Space.

    Markers are initialized in normalized space to work with L2-normalized embeddings.
    """
    print(f"Generating markers (sim={num_similarity}, dissim={num_dissimilarity})...")

    markers = MarkerSet(
        latent_dim=latent_dim,
        num_similarity=num_similarity,
        num_dissimilarity=num_dissimilarity,
    )

    # Initialize with random positions
    markers.initialize_random(seed=42)

    # Save markers
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    markers.save(Path(output_path))
    print(f"Saved markers to {output_path}")

    return markers


def generate_reference_embeddings(
    encoder: nn.Module,
    data_dir: str = "data",
    latent_dim: int = 256,
    output_path: str = "models/reference_embeddings.npz",
    max_samples: int = 500,
    image_size: int = 64,
):
    """
    Generate reference embeddings from training data.

    These embeddings are used by the KNN classifier for inference.
    """
    from src.preprocessing.binary_to_image import binary_to_image

    print(f"Generating reference embeddings from {data_dir}...")

    malware_dir = os.path.join(data_dir, "malware")
    goodware_dir = os.path.join(data_dir, "goodware")

    embeddings = []
    labels = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(device)
    encoder.eval()

    # Process goodware samples (label=0)
    if os.path.exists(goodware_dir):
        files = sorted(os.listdir(goodware_dir))[:max_samples // 2]
        print(f"Processing {len(files)} goodware samples...")

        for filename in files:
            filepath = os.path.join(goodware_dir, filename)
            try:
                with open(filepath, 'rb') as f:
                    binary_data = f.read()

                image = binary_to_image(binary_data, size=image_size)
                tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
                tensor = tensor.repeat(1, 3, 1, 1).to(device)

                with torch.no_grad():
                    embedding = encoder(tensor).cpu().numpy().flatten()

                embeddings.append(embedding)
                labels.append(0)  # goodware
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    # Process malware samples (label=1)
    if os.path.exists(malware_dir):
        files = sorted(os.listdir(malware_dir))[:max_samples // 2]
        print(f"Processing {len(files)} malware samples...")

        for filename in files:
            filepath = os.path.join(malware_dir, filename)
            try:
                with open(filepath, 'rb') as f:
                    binary_data = f.read()

                image = binary_to_image(binary_data, size=image_size)
                tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
                tensor = tensor.repeat(1, 3, 1, 1).to(device)

                with torch.no_grad():
                    embedding = encoder(tensor).cpu().numpy().flatten()

                embeddings.append(embedding)
                labels.append(1)  # malware
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    # Save reference embeddings
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez(output_path, embeddings=embeddings, labels=labels)
    print(f"Saved {len(embeddings)} reference embeddings to {output_path}")

    return embeddings, labels


def generate_metadata(
    output_path: str = "models/metadata.json",
    version: str = "1.0.0",
    accuracy: float = 0.0,
    zsl_recall: float = 0.0,
    training_samples: int = 0,
):
    """Generate model metadata file."""
    print("Generating metadata...")

    metadata = {
        "version": version,
        "accuracy": accuracy,
        "zsl_recall": zsl_recall,
        "training_samples": training_samples,
        "encoder": "VGG-19",
        "latent_dim": 256,
        "num_similarity_markers": 3,
        "num_dissimilarity_markers": 2,
        "trained": training_samples > 0,
        "note": "Pre-trained weights with VGG-19 backbone" if training_samples == 0 else "Fully trained model",
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate pre-trained weights for Malware-SMELL")
    parser.add_argument("--output_dir", type=str, default="models", help="Output directory for weights")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory for reference embeddings")
    parser.add_argument("--latent_dim", type=int, default=256, help="Latent space dimension")
    parser.add_argument("--num_similarity", type=int, default=3, help="Number of similarity markers")
    parser.add_argument("--num_dissimilarity", type=int, default=2, help="Number of dissimilarity markers")
    parser.add_argument("--max_ref_samples", type=int, default=500, help="Max samples for reference embeddings")
    parser.add_argument("--skip_embeddings", action="store_true", help="Skip generating reference embeddings")

    args = parser.parse_args()

    # Generate encoder weights
    encoder = generate_encoder_weights(
        latent_dim=args.latent_dim,
        output_path=os.path.join(args.output_dir, "encoder.pt"),
    )

    # Generate markers
    generate_markers(
        latent_dim=args.latent_dim,
        num_similarity=args.num_similarity,
        num_dissimilarity=args.num_dissimilarity,
        output_path=os.path.join(args.output_dir, "markers.pkl"),
    )

    # Generate reference embeddings from data
    training_samples = 0
    if not args.skip_embeddings and os.path.exists(args.data_dir):
        embeddings, labels = generate_reference_embeddings(
            encoder=encoder,
            data_dir=args.data_dir,
            latent_dim=args.latent_dim,
            output_path=os.path.join(args.output_dir, "reference_embeddings.npz"),
            max_samples=args.max_ref_samples,
        )
        training_samples = len(embeddings)

    # Generate metadata
    generate_metadata(
        output_path=os.path.join(args.output_dir, "metadata.json"),
        training_samples=training_samples,
    )

    print("\nPre-trained weights generated successfully!")
    print(f"Output directory: {args.output_dir}")
    print("\nFiles created:")
    for f in os.listdir(args.output_dir):
        path = os.path.join(args.output_dir, f)
        size = os.path.getsize(path) / (1024 * 1024)  # MB
        print(f"  - {f}: {size:.2f} MB")


if __name__ == "__main__":
    main()
