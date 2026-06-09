#!/usr/bin/env python3
"""
Quick training script for bootstrapping the model.

This script:
1. Uses a small dataset (100-500 samples)
2. Trains for fewer epochs
3. Produces a working (not optimal) model

Usage:
    python quick_train.py --data ./data/samples --output ./models/quick_model.pt
    python quick_train.py --synthetic --output ./models/quick_model.pt
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet
from src.preprocessing.binary_to_image import binary_to_image


class SimpleDataset(Dataset):
    """Simple dataset that loads binary files and converts to images."""

    def __init__(self, data_dir: str, image_size: int = 64, max_samples: int = None):
        self.image_size = image_size
        self.samples = []

        malware_dir = os.path.join(data_dir, "malware")
        goodware_dir = os.path.join(data_dir, "goodware")

        # Load goodware (label=0)
        if os.path.exists(goodware_dir):
            for f in sorted(os.listdir(goodware_dir)):
                if f.endswith(('.bin', '.exe', '.dll', '.bytes')):
                    self.samples.append((os.path.join(goodware_dir, f), 0))

        # Load malware (label=1)
        if os.path.exists(malware_dir):
            for f in sorted(os.listdir(malware_dir)):
                if f.endswith(('.bin', '.exe', '.dll', '.bytes')):
                    self.samples.append((os.path.join(malware_dir, f), 1))

        if max_samples and len(self.samples) > max_samples:
            # Balance the dataset
            goodware = [s for s in self.samples if s[1] == 0][:max_samples // 2]
            malware = [s for s in self.samples if s[1] == 1][:max_samples // 2]
            self.samples = goodware + malware
            np.random.shuffle(self.samples)

        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        try:
            with open(filepath, 'rb') as f:
                data = f.read()

            image = binary_to_image(data, size=self.image_size)
            tensor = torch.from_numpy(image).float().unsqueeze(0)
            tensor = tensor.repeat(3, 1, 1)  # Repeat grayscale to RGB
            return tensor, label
        except Exception as e:
            # Return zeros on error
            return torch.zeros(3, self.image_size, self.image_size), label


class ContrastiveLoss(nn.Module):
    """Simple contrastive loss for training."""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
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

        # Different class: push apart
        diff_loss = labels.float() * torch.clamp(self.margin - distances, min=0) ** 2

        return torch.mean(same_loss + diff_loss)


def create_pairs_batch(batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create pairs from a batch for contrastive learning."""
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

    return pair_images1, pair_images2, pair_labels


def train_epoch(
    encoder: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> float:
    """Train for one epoch."""
    encoder.train()
    total_loss = 0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        images1, images2, pair_labels = create_pairs_batch(batch)

        if images1 is None:
            continue

        images1 = images1.to(device)
        images2 = images2.to(device)
        pair_labels = pair_labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        z1 = encoder(images1)
        z2 = encoder(images2)

        # Compute loss
        loss = criterion(z1, z2, pair_labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix(loss=loss.item())

    return total_loss / max(num_batches, 1)


def evaluate(
    encoder: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate the model."""
    encoder.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            images1, images2, pair_labels = create_pairs_batch(batch)

            if images1 is None:
                continue

            images1 = images1.to(device)
            images2 = images2.to(device)
            pair_labels = pair_labels.to(device)

            z1 = encoder(images1)
            z2 = encoder(images2)

            loss = criterion(z1, z2, pair_labels)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / max(num_batches, 1)


def update_markers_from_embeddings(
    encoder: nn.Module,
    dataloader: DataLoader,
    markers: MarkerSet,
    device: torch.device,
):
    """Update markers using K-means on embeddings."""
    from sklearn.cluster import KMeans

    encoder.eval()
    embeddings_list = []
    labels_list = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            z = encoder(images).cpu().numpy()
            embeddings_list.append(z)
            labels_list.append(labels.numpy())

    embeddings = np.vstack(embeddings_list)
    labels = np.concatenate(labels_list)

    # Compute S-vectors for similar pairs (same class)
    similar_s_vectors = []
    # Compute S-vectors for dissimilar pairs (different class)
    dissimilar_s_vectors = []

    # Sample pairs
    for i in range(min(1000, len(embeddings))):
        for j in range(i + 1, min(i + 10, len(embeddings))):
            s_vec = np.abs(embeddings[i] - embeddings[j])
            if labels[i] == labels[j]:
                similar_s_vectors.append(s_vec)
            else:
                dissimilar_s_vectors.append(s_vec)

    if similar_s_vectors and dissimilar_s_vectors:
        similar_s_vectors = np.array(similar_s_vectors)
        dissimilar_s_vectors = np.array(dissimilar_s_vectors)
        markers.initialize_from_data(similar_s_vectors, dissimilar_s_vectors)
        print(f"Updated markers from {len(similar_s_vectors)} similar and {len(dissimilar_s_vectors)} dissimilar pairs")


def save_model(
    encoder: nn.Module,
    markers: MarkerSet,
    output_dir: str,
    embeddings: np.ndarray = None,
    labels: np.ndarray = None,
    metadata: dict = None,
):
    """Save model and markers."""
    os.makedirs(output_dir, exist_ok=True)

    # Save encoder
    torch.save(encoder.state_dict(), os.path.join(output_dir, "encoder.pt"))
    print(f"Saved encoder to {output_dir}/encoder.pt")

    # Save markers
    markers.save(Path(output_dir) / "markers.pkl")
    print(f"Saved markers to {output_dir}/markers.pkl")

    # Save reference embeddings
    if embeddings is not None and labels is not None:
        np.savez(
            os.path.join(output_dir, "reference_embeddings.npz"),
            embeddings=embeddings,
            labels=labels,
        )
        print(f"Saved {len(embeddings)} reference embeddings")

    # Save metadata
    if metadata is None:
        metadata = {}
    metadata.update({
        "version": "1.0.0",
        "encoder": "VGG-19",
        "latent_dim": 256,
        "num_similarity_markers": markers.num_similarity,
        "num_dissimilarity_markers": markers.num_dissimilarity,
        "trained": True,
    })
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def generate_reference_embeddings(
    encoder: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_samples: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate reference embeddings from the dataset."""
    encoder.eval()
    embeddings_list = []
    labels_list = []

    with torch.no_grad():
        for images, labels in dataloader:
            if len(embeddings_list) * len(images) >= max_samples:
                break
            images = images.to(device)
            z = encoder(images).cpu().numpy()
            embeddings_list.append(z)
            labels_list.append(labels.numpy())

    embeddings = np.vstack(embeddings_list)[:max_samples]
    labels = np.concatenate(labels_list)[:max_samples]

    return embeddings, labels


def generate_synthetic_data(output_dir: str, count: int = 250) -> str:
    """Generate synthetic training data for quick testing."""
    import random

    data_dir = os.path.join(output_dir, "synthetic_data")
    malware_dir = os.path.join(data_dir, "malware")
    goodware_dir = os.path.join(data_dir, "goodware")

    os.makedirs(malware_dir, exist_ok=True)
    os.makedirs(goodware_dir, exist_ok=True)

    print(f"Generating {count} synthetic samples per class...")

    # Generate malware-like samples (high entropy)
    for i in range(count):
        size = random.randint(10000, 50000)
        data = os.urandom(size)
        path = os.path.join(malware_dir, f"malware_{i:05d}.bin")
        with open(path, 'wb') as f:
            f.write(data)

    # Generate goodware-like samples (structured, lower entropy)
    for i in range(count):
        size = random.randint(10000, 50000)
        data = bytearray()

        # PE-like structure
        data.extend(b'MZ')
        data.extend(os.urandom(60))
        data.extend(b'PE\x00\x00')

        # Repeating patterns (lower entropy)
        pattern = b'\x55\x8B\xEC\x83\xEC\x10\x89\x4D\xFC'
        while len(data) < size:
            if random.random() > 0.3:
                data.extend(pattern)
            else:
                text = f"String_{random.randint(0, 1000)}\x00"
                data.extend(text.encode('utf-8', errors='ignore'))
            data.extend(os.urandom(8))

        data = bytes(data[:size])
        path = os.path.join(goodware_dir, f"goodware_{i:05d}.bin")
        with open(path, 'wb') as f:
            f.write(data)

    print(f"Synthetic data generated in {data_dir}")
    return data_dir


def quick_train(data_dir: str, output_path: str, epochs: int = 10):
    """
    Quick training function for bootstrapping the model.

    Args:
        data_dir: Directory with malware/ and goodware/ subdirectories
        output_path: Path to save the trained model
        epochs: Number of training epochs
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Quick training on {device}")

    # Load data
    dataset = SimpleDataset(data_dir, max_samples=500)

    if len(dataset) == 0:
        raise ValueError(f"No samples found in {data_dir}")

    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    # Initialize
    encoder = VGG19Encoder(latent_dim=256, pretrained=True).to(device)
    markers = MarkerSet(latent_dim=256, num_similarity=3, num_dissimilarity=2)
    markers.initialize_random()

    criterion = ContrastiveLoss(margin=1.0)
    optimizer = optim.Adam(encoder.parameters(), lr=0.001)

    # Train
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(encoder, train_loader, optimizer, criterion, device, epoch)
        val_loss = evaluate(encoder, val_loader, criterion, device)
        print(f"Epoch {epoch}: Train={train_loss:.4f}, Val={val_loss:.4f}")

    # Update markers and save
    full_loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    update_markers_from_embeddings(encoder, full_loader, markers, device)
    embeddings, labels = generate_reference_embeddings(encoder, full_loader, device)

    output_dir = os.path.dirname(output_path) or "."
    save_model(encoder, markers, output_dir, embeddings, labels)
    print(f"Model saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Quick train Malware-SMELL model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with existing data
  python quick_train.py --data_dir ./data --output_dir ./models

  # Generate synthetic data and train
  python quick_train.py --synthetic --output_dir ./models

  # Quick bootstrap (5 epochs)
  python quick_train.py --synthetic --epochs 5 --output_dir ./models
        """
    )
    parser.add_argument("--data_dir", "--data", type=str, default="data", help="Data directory")
    parser.add_argument("--output_dir", "--output", type=str, default="models", help="Output directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--latent_dim", type=int, default=256, help="Latent dimension")
    parser.add_argument("--max_samples", type=int, default=500, help="Max training samples")
    parser.add_argument("--image_size", type=int, default=64, help="Image size")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze VGG backbone")
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Do not download/use ImageNet VGG-19 weights; intended for offline smoke runs only",
    )
    parser.add_argument("--load_checkpoint", type=str, default=None, help="Load from checkpoint")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic training data")

    args = parser.parse_args()

    # Generate synthetic data if requested
    if args.synthetic:
        args.data_dir = generate_synthetic_data(args.output_dir, count=args.max_samples // 2)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    print(f"Loading data from {args.data_dir}...")
    dataset = SimpleDataset(
        args.data_dir,
        image_size=args.image_size,
        max_samples=args.max_samples,
    )

    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Initialize model
    print("Initializing encoder...")
    encoder = VGG19Encoder(
        latent_dim=args.latent_dim,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    # Load checkpoint if provided
    if args.load_checkpoint and os.path.exists(args.load_checkpoint):
        print(f"Loading checkpoint from {args.load_checkpoint}")
        encoder.load_state_dict(torch.load(args.load_checkpoint, map_location=device))

    # Initialize markers
    markers = MarkerSet(
        latent_dim=args.latent_dim,
        num_similarity=3,
        num_dissimilarity=2,
    )
    markers.initialize_random()

    # Setup training
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = optim.Adam(encoder.parameters(), lr=args.lr)

    # Training loop
    best_val_loss = float('inf')
    print(f"\nStarting training for {args.epochs} epochs...")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(encoder, train_loader, optimizer, criterion, device, epoch)
        val_loss = evaluate(encoder, val_loader, criterion, device)

        print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print("  -> New best model!")

    # Update markers from learned embeddings
    print("\nUpdating markers from learned embeddings...")
    full_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    update_markers_from_embeddings(encoder, full_loader, markers, device)

    # Generate reference embeddings
    print("Generating reference embeddings...")
    embeddings, labels = generate_reference_embeddings(encoder, full_loader, device, max_samples=500)

    # Calculate simple accuracy
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score

    knn = KNeighborsClassifier(n_neighbors=3)
    cv_scores = cross_val_score(knn, embeddings, labels, cv=5)
    accuracy = cv_scores.mean()
    print(f"Cross-validation accuracy: {accuracy:.4f} (+/- {cv_scores.std():.4f})")

    # Save model
    print(f"\nSaving model to {args.output_dir}...")
    save_model(
        encoder,
        markers,
        args.output_dir,
        embeddings=embeddings,
        labels=labels,
        metadata={
            "training_samples": len(dataset),
            "accuracy": float(accuracy),
            "epochs": args.epochs,
            "pretrained": not args.no_pretrained,
            "claim_boundary": "ML-0 pipeline smoke only; not a production detection quality claim.",
        },
    )

    print("\nTraining complete!")
    print(f"Model files saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
