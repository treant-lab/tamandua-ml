#!/usr/bin/env python3
"""
Full training pipeline for Malware-SMELL model.

This script orchestrates the complete training workflow:
1. Download/prepare samples (synthetic or real)
2. Preprocess binaries to images
3. Train model with contrastive loss
4. Evaluate performance
5. Export for production

Usage:
    # Quick training with synthetic data (for testing)
    python training_pipeline.py --mode quick --output_dir models/

    # Full training with custom data
    python training_pipeline.py --mode full --data_dir data/ --output_dir models/

    # Generate pretrained weights only
    python training_pipeline.py --mode pretrained --output_dir models/
"""

import os
import sys
import json
import hashlib
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet
from src.preprocessing.binary_to_image import binary_to_image
from src.training.dataset import MalwareDataset, get_dataloaders, create_quick_dataloaders
from src.training.trainer import Trainer, ContrastiveLoss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG = {
    "model": {
        "latent_dim": 256,
        "num_similarity_markers": 3,
        "num_dissimilarity_markers": 2,
        "image_size": 64,
        "freeze_backbone": False,
    },
    "training": {
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.0001,
        "early_stopping_patience": 10,
        "scheduler_patience": 5,
        "contrastive_margin": 1.0,
        "gradient_accumulation_steps": 1,
        "mixed_precision": True,
        "num_workers": 4,
        "pin_memory": True,
    },
    "quick_training": {
        "epochs": 10,
        "batch_size": 16,
        "learning_rate": 0.001,
        "max_samples": 500,
    },
    "large_scale": {
        "epochs": 30,
        "batch_size": 64,
        "learning_rate": 0.0001,
        "gradient_accumulation_steps": 4,
        "checkpoint_every_n_epochs": 5,
        "samples_per_epoch": 50000,
        "mixed_precision": True,
    },
    "distributed": {
        "enabled": False,
        "backend": "nccl",
        "world_size": 1,
        "local_rank": 0,
    },
    "data": {
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
    },
    "checkpointing": {
        "save_best": True,
        "save_last": True,
        "save_every_n_epochs": 10,
        "max_checkpoints": 5,
    },
}


# =============================================================================
# Pipeline Steps
# =============================================================================

def generate_synthetic_data(output_dir: str, count: int = 500) -> str:
    """Generate synthetic training data."""
    import random

    data_dir = os.path.join(output_dir, "data")
    malware_dir = os.path.join(data_dir, "malware")
    goodware_dir = os.path.join(data_dir, "goodware")

    os.makedirs(malware_dir, exist_ok=True)
    os.makedirs(goodware_dir, exist_ok=True)

    logger.info(f"Generating {count} synthetic samples per class...")

    # Generate malware-like samples (high entropy)
    for i in range(count):
        size = random.randint(10000, 100000)
        data = os.urandom(size)
        path = os.path.join(malware_dir, f"malware_{i:05d}.bin")
        with open(path, 'wb') as f:
            f.write(data)

    # Generate goodware-like samples (structured, lower entropy)
    for i in range(count):
        size = random.randint(10000, 100000)
        data = bytearray()

        # PE-like structure
        data.extend(b'MZ')
        data.extend(os.urandom(60))
        data.extend(b'PE\x00\x00')

        # Repeating patterns
        pattern = b'\x55\x8B\xEC\x83\xEC\x10\x89\x4D\xFC'
        while len(data) < size:
            if random.random() > 0.3:
                data.extend(pattern)
            else:
                text = f"String_{random.randint(0, 1000)}\x00"
                data.extend(text.encode('utf-8', errors='ignore'))
            data.extend(os.urandom(16))

        data = bytes(data[:size])
        path = os.path.join(goodware_dir, f"goodware_{i:05d}.bin")
        with open(path, 'wb') as f:
            f.write(data)

    logger.info(f"Synthetic data generated in {data_dir}")
    return data_dir


def initialize_model(config: Dict, device: torch.device) -> Tuple[VGG19Encoder, MarkerSet]:
    """Initialize encoder and markers."""
    logger.info("Initializing model components...")

    encoder = VGG19Encoder(
        latent_dim=config["model"]["latent_dim"],
        pretrained=True,
        freeze_backbone=config["model"].get("freeze_backbone", False),
    ).to(device)

    markers = MarkerSet(
        latent_dim=config["model"]["latent_dim"],
        num_similarity=config["model"]["num_similarity_markers"],
        num_dissimilarity=config["model"]["num_dissimilarity_markers"],
    )
    markers.initialize_random(seed=42)

    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    logger.info(f"Encoder: {total_params:,} params, {trainable_params:,} trainable")

    return encoder, markers


def train_model(
    encoder: VGG19Encoder,
    markers: MarkerSet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict,
    output_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Train the model."""
    logger.info("Starting training...")

    trainer = Trainer(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config["training"]["learning_rate"],
        epochs=config["training"]["epochs"],
        device=device,
        model_save_path=os.path.join(output_dir, "encoder.pt"),
        markers_save_path=os.path.join(output_dir, "markers.pkl"),
        early_stopping_patience=config["training"]["early_stopping_patience"],
        scheduler_patience=config["training"]["scheduler_patience"],
        contrastive_margin=config["training"]["contrastive_margin"],
        similarity_markers=markers.similarity_markers,
        dissimilarity_markers=markers.dissimilarity_markers,
    )

    results = trainer.train()
    return results


def update_markers_from_embeddings(
    encoder: VGG19Encoder,
    dataloader: DataLoader,
    markers: MarkerSet,
    device: torch.device,
) -> None:
    """Update markers using K-means on learned embeddings."""
    from sklearn.cluster import KMeans

    logger.info("Updating markers from learned embeddings...")

    encoder.eval()
    embeddings_list = []
    labels_list = []

    with torch.no_grad():
        for images, labels in dataloader:
            # Handle grayscale images
            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            images = images.to(device)
            z = encoder(images).cpu().numpy()
            embeddings_list.append(z)
            labels_list.append(labels.numpy())

    embeddings = np.vstack(embeddings_list)
    labels = np.concatenate(labels_list)

    # Compute S-vectors for pairs
    similar_s_vectors = []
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
        logger.info(f"Updated markers from {len(similar_s_vectors)} similar "
                    f"and {len(dissimilar_s_vectors)} dissimilar pairs")


def generate_reference_embeddings(
    encoder: VGG19Encoder,
    dataloader: DataLoader,
    device: torch.device,
    max_samples: int = 500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate reference embeddings for KNN classification.

    Returns:
        (embeddings, labels, hashes) where hashes are SHA256 of sample files
    """
    logger.info("Generating reference embeddings...")

    encoder.eval()
    embeddings_list = []
    labels_list = []
    hashes_list = []

    with torch.no_grad():
        for images, labels in dataloader:
            if len(embeddings_list) * images.shape[0] >= max_samples:
                break

            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            images = images.to(device)
            z = encoder(images).cpu().numpy()
            embeddings_list.append(z)
            labels_list.append(labels.numpy())

    embeddings = np.vstack(embeddings_list)[:max_samples]
    labels = np.concatenate(labels_list)[:max_samples]

    # Compute SHA256 hashes from the dataset
    # Access the underlying dataset from the dataloader
    if hasattr(dataloader.dataset, 'dataset'):
        # Wrapped dataset (from train/val/test split)
        base_dataset = dataloader.dataset.dataset
    else:
        base_dataset = dataloader.dataset

    # Get samples corresponding to the embeddings we generated
    sample_count = 0
    for images, _ in dataloader:
        batch_size = images.shape[0]
        if sample_count + batch_size > len(embeddings):
            batch_size = len(embeddings) - sample_count

        # Get file paths for this batch from the base dataset
        for i in range(batch_size):
            actual_idx = sample_count + i
            if actual_idx >= len(embeddings):
                break

            # Try to get the file path from the dataset
            if hasattr(base_dataset, 'samples') and actual_idx < len(base_dataset.samples):
                file_path = base_dataset.samples[actual_idx][0]
                try:
                    with open(file_path, 'rb') as f:
                        data = f.read()
                    sha256_hash = hashlib.sha256(data).hexdigest()
                    hashes_list.append(sha256_hash)
                except Exception as e:
                    logger.warning(f"Could not compute hash for {file_path}: {e}")
                    hashes_list.append(f"hash_error_{actual_idx}")
            else:
                hashes_list.append(f"hash_unknown_{actual_idx}")

        sample_count += batch_size
        if sample_count >= len(embeddings):
            break

    # Pad hashes if needed
    while len(hashes_list) < len(embeddings):
        hashes_list.append(f"hash_missing_{len(hashes_list)}")

    hashes = np.array(hashes_list[:len(embeddings)], dtype=object)

    logger.info(f"Generated {len(embeddings)} reference embeddings with {len(hashes)} hashes")
    return embeddings, labels, hashes


def evaluate_model(
    encoder: VGG19Encoder,
    markers: MarkerSet,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model performance."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    logger.info("Evaluating model...")

    encoder.eval()
    all_preds = []
    all_labels = []

    sim_markers = torch.tensor(markers.similarity_markers, device=device)
    dissim_markers = torch.tensor(markers.dissimilarity_markers, device=device)

    with torch.no_grad():
        for images, labels in test_loader:
            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            images = images.to(device)

            embeddings = encoder(images)

            # Classify based on marker distances
            sim_dist = torch.cdist(embeddings, sim_markers).min(dim=1)[0]
            dissim_dist = torch.cdist(embeddings, dissim_markers).min(dim=1)[0]

            # Malware if closer to dissimilarity markers
            preds = (dissim_dist < sim_dist).long().cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }

    logger.info(f"Evaluation: Accuracy={accuracy:.4f}, F1={f1:.4f}")
    return metrics


def save_model(
    encoder: VGG19Encoder,
    markers: MarkerSet,
    output_dir: str,
    embeddings: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    hashes: Optional[np.ndarray] = None,
    metrics: Optional[Dict] = None,
) -> None:
    """Save model components."""
    os.makedirs(output_dir, exist_ok=True)

    # Save encoder weights
    encoder_path = os.path.join(output_dir, "encoder.pt")
    torch.save(encoder.state_dict(), encoder_path)
    logger.info(f"Saved encoder to {encoder_path}")

    # Save markers
    markers_path = os.path.join(output_dir, "markers.pkl")
    markers.save(Path(markers_path))
    logger.info(f"Saved markers to {markers_path}")

    # Save reference embeddings with hashes
    if embeddings is not None and labels is not None:
        ref_path = os.path.join(output_dir, "reference_embeddings.npz")
        if hashes is not None:
            np.savez(ref_path, embeddings=embeddings, labels=labels, hashes=hashes)
            logger.info(f"Saved {len(embeddings)} reference embeddings with SHA256 hashes")
        else:
            np.savez(ref_path, embeddings=embeddings, labels=labels)
            logger.info(f"Saved {len(embeddings)} reference embeddings (no hashes)")

    # Save metadata
    metadata = {
        "version": "1.0.0",
        "encoder": "VGG-19",
        "latent_dim": 256,
        "num_similarity_markers": markers.num_similarity,
        "num_dissimilarity_markers": markers.num_dissimilarity,
        "trained": True,
        "training_date": datetime.now().isoformat(),
    }
    if metrics:
        metadata.update(metrics)

    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {metadata_path}")


# =============================================================================
# Main Pipeline
# =============================================================================

def run_quick_pipeline(output_dir: str, config: Dict) -> None:
    """Run quick training pipeline with synthetic data."""
    logger.info("=" * 60)
    logger.info("Running QUICK training pipeline")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Generate synthetic data
    data_dir = generate_synthetic_data(
        output_dir,
        count=config["quick_training"]["max_samples"] // 2
    )

    # Create dataloaders
    train_loader, val_loader = create_quick_dataloaders(
        data_dir,
        batch_size=config["quick_training"]["batch_size"],
        max_samples=config["quick_training"]["max_samples"],
        image_size=config["model"]["image_size"],
    )

    # Initialize model
    encoder, markers = initialize_model(config, device)

    # Quick training config
    quick_config = config.copy()
    quick_config["training"] = {
        "epochs": config["quick_training"]["epochs"],
        "learning_rate": config["quick_training"]["learning_rate"],
        "batch_size": config["quick_training"]["batch_size"],
        "early_stopping_patience": 5,
        "scheduler_patience": 3,
        "contrastive_margin": 1.0,
    }

    # Train
    train_model(encoder, markers, train_loader, val_loader, quick_config, output_dir, device)

    # Update markers
    full_loader = DataLoader(
        train_loader.dataset.dataset,
        batch_size=config["quick_training"]["batch_size"],
        shuffle=False,
    )
    update_markers_from_embeddings(encoder, full_loader, markers, device)

    # Generate reference embeddings with hashes
    embeddings, labels, hashes = generate_reference_embeddings(encoder, full_loader, device)

    # Evaluate
    metrics = evaluate_model(encoder, markers, val_loader, device)

    # Save
    save_model(encoder, markers, output_dir, embeddings, labels, hashes, metrics)

    logger.info("Quick pipeline complete!")


def run_full_pipeline(data_dir: str, output_dir: str, config: Dict) -> None:
    """Run full training pipeline with provided data."""
    logger.info("=" * 60)
    logger.info("Running FULL training pipeline")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Create dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=data_dir,
        image_size=config["model"]["image_size"],
        batch_size=config["training"]["batch_size"],
        train_ratio=config["data"]["train_ratio"],
        validation_ratio=config["data"]["val_ratio"],
        test_ratio=config["data"]["test_ratio"],
        num_workers=0,  # Safe for Windows
    )

    # Initialize model
    encoder, markers = initialize_model(config, device)

    # Train
    train_model(encoder, markers, train_loader, val_loader, config, output_dir, device)

    # Update markers
    full_loader = DataLoader(
        train_loader.dataset.dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
    )
    update_markers_from_embeddings(encoder, full_loader, markers, device)

    # Generate reference embeddings with hashes
    embeddings, labels, hashes = generate_reference_embeddings(encoder, full_loader, device)

    # Evaluate
    metrics = evaluate_model(encoder, markers, test_loader, device)

    # Save
    save_model(encoder, markers, output_dir, embeddings, labels, hashes, metrics)

    logger.info("Full pipeline complete!")


def run_pretrained_pipeline(output_dir: str, config: Dict) -> None:
    """Generate pretrained weights without training."""
    logger.info("=" * 60)
    logger.info("Generating PRETRAINED weights")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize with pretrained VGG-19
    encoder, markers = initialize_model(config, device)

    # Save without training
    metadata = {
        "accuracy": 0.0,
        "f1_score": 0.0,
        "note": "Pretrained weights - not trained on malware data",
    }
    save_model(encoder, markers, output_dir, metrics=metadata)

    logger.info("Pretrained weights generated!")


def run_large_scale_pipeline(data_dir: str, output_dir: str, config: Dict) -> None:
    """
    Run large-scale training pipeline for 100K+ samples.

    Features:
    - Gradient accumulation for effective larger batches
    - Mixed precision training (FP16) for memory efficiency
    - Periodic checkpointing
    - Memory-efficient data loading
    """
    logger.info("=" * 60)
    logger.info("Running LARGE-SCALE training pipeline")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Check for CUDA
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Large-scale config
    ls_config = config.get("large_scale", {})
    batch_size = ls_config.get("batch_size", 64)
    grad_accum = ls_config.get("gradient_accumulation_steps", 4)
    use_amp = ls_config.get("mixed_precision", True) and device.type == "cuda"

    effective_batch_size = batch_size * grad_accum
    logger.info(f"Effective batch size: {effective_batch_size} (batch={batch_size}, accum={grad_accum})")

    # Create dataloaders with memory efficiency
    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=data_dir,
        image_size=config["model"]["image_size"],
        batch_size=batch_size,
        train_ratio=config["data"]["train_ratio"],
        validation_ratio=config["data"]["val_ratio"],
        test_ratio=config["data"]["test_ratio"],
        num_workers=config["training"].get("num_workers", 4),
    )

    # Initialize model
    encoder, markers = initialize_model(config, device)

    # Optimizer with adjusted learning rate for effective batch size
    base_lr = ls_config.get("learning_rate", 0.0001)
    scaled_lr = base_lr * (effective_batch_size / 32)  # Linear scaling rule
    optimizer = optim.AdamW(encoder.parameters(), lr=scaled_lr, weight_decay=0.01)

    # Learning rate scheduler with warmup
    num_epochs = ls_config.get("epochs", 30)
    warmup_epochs = max(1, num_epochs // 10)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (num_epochs - warmup_epochs)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss function with markers
    sim_markers = torch.tensor(markers.similarity_markers, device=device, dtype=torch.float32)
    dissim_markers = torch.tensor(markers.dissimilarity_markers, device=device, dtype=torch.float32)
    criterion = ContrastiveLoss(margin=config["training"].get("contrastive_margin", 1.0))

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # Training state
    best_val_loss = float('inf')
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger.info(f"Starting training for {num_epochs} epochs...")
    logger.info(f"Mixed precision: {use_amp}")

    for epoch in range(1, num_epochs + 1):
        encoder.train()
        total_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()

        for batch_idx, (images, labels) in enumerate(train_loader):
            # Handle grayscale images
            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            images = images.to(device)
            labels = labels.to(device)

            # Create pairs within batch
            if len(images) < 2:
                continue

            idx1 = torch.arange(0, len(images) - 1, device=device)
            idx2 = torch.arange(1, len(images), device=device)
            pair_labels = (labels[idx1] != labels[idx2]).long()

            # Forward pass with mixed precision
            if use_amp:
                with torch.cuda.amp.autocast():
                    z1 = encoder(images[idx1])
                    z2 = encoder(images[idx2])
                    loss = criterion(z1, z2, pair_labels)
                    loss = loss / grad_accum

                scaler.scale(loss).backward()
            else:
                z1 = encoder(images[idx1])
                z2 = encoder(images[idx2])
                loss = criterion(z1, z2, pair_labels)
                loss = loss / grad_accum
                loss.backward()

            total_loss += loss.item() * grad_accum
            num_batches += 1

            # Gradient accumulation step
            if (batch_idx + 1) % grad_accum == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

        # Handle remaining gradients
        if num_batches % grad_accum != 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        avg_train_loss = total_loss / max(num_batches, 1)

        # Validation
        encoder.eval()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for images, labels in val_loader:
                if images.shape[1] == 1:
                    images = images.repeat(1, 3, 1, 1)
                images = images.to(device)
                labels = labels.to(device)

                if len(images) < 2:
                    continue

                idx1 = torch.arange(0, len(images) - 1, device=device)
                idx2 = torch.arange(1, len(images), device=device)
                pair_labels = (labels[idx1] != labels[idx2]).long()

                if use_amp:
                    with torch.cuda.amp.autocast():
                        z1 = encoder(images[idx1])
                        z2 = encoder(images[idx2])
                        loss = criterion(z1, z2, pair_labels)
                else:
                    z1 = encoder(images[idx1])
                    z2 = encoder(images[idx2])
                    loss = criterion(z1, z2, pair_labels)

                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)

        # Update scheduler
        scheduler.step()

        logger.info(f"Epoch {epoch}/{num_epochs} - "
                   f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
                   f"LR: {scheduler.get_last_lr()[0]:.6f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(encoder.state_dict(), os.path.join(output_dir, "encoder.pt"))
            logger.info(f"  -> New best model saved (val_loss={avg_val_loss:.4f})")

        # Periodic checkpointing
        checkpoint_interval = ls_config.get("checkpoint_every_n_epochs", 5)
        if epoch % checkpoint_interval == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": avg_val_loss,
            }, checkpoint_path)
            logger.info(f"  -> Checkpoint saved to {checkpoint_path}")

    # Final model save
    logger.info("Training complete. Saving final model...")

    # Update markers from learned embeddings
    full_loader = DataLoader(
        train_loader.dataset.dataset if hasattr(train_loader.dataset, 'dataset') else train_loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    update_markers_from_embeddings(encoder, full_loader, markers, device)

    # Generate reference embeddings with hashes
    embeddings, ref_labels, hashes = generate_reference_embeddings(encoder, full_loader, device, max_samples=5000)

    # Evaluate
    metrics = evaluate_model(encoder, markers, test_loader, device)

    # Save
    save_model(encoder, markers, output_dir, embeddings, ref_labels, hashes, metrics)

    logger.info("Large-scale pipeline complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Malware-SMELL Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick training with synthetic data
  python training_pipeline.py --mode quick --output_dir models/

  # Full training with custom data
  python training_pipeline.py --mode full --data_dir data/ --output_dir models/

  # Large-scale training (100K+ samples)
  python training_pipeline.py --mode large --data_dir data/ --output_dir models/

  # Generate pretrained weights only
  python training_pipeline.py --mode pretrained --output_dir models/

  # Use custom config file
  python training_pipeline.py --mode full --data_dir data/ --output_dir models/ --config configs/custom.json
        """
    )

    parser.add_argument("--mode", type=str, required=True,
                        choices=["quick", "full", "large", "pretrained"],
                        help="Pipeline mode: quick (testing), full (standard), large (100K+), pretrained")
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Output directory for model files")
    parser.add_argument("--data_dir", type=str,
                        help="Data directory (required for full/large mode)")
    parser.add_argument("--epochs", type=int,
                        help="Override number of epochs")
    parser.add_argument("--batch_size", type=int,
                        help="Override batch size")
    parser.add_argument("--config", type=str,
                        help="Path to custom config JSON")
    parser.add_argument("--resume", type=str,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--distributed", action="store_true",
                        help="Enable distributed training (use with torchrun)")

    args = parser.parse_args()

    # Load config
    config = DEFAULT_CONFIG.copy()
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            custom_config = json.load(f)
            for key in custom_config:
                if key in config:
                    if isinstance(config[key], dict):
                        config[key].update(custom_config[key])
                    else:
                        config[key] = custom_config[key]

    # Apply command line overrides
    if args.epochs:
        config["training"]["epochs"] = args.epochs
        config["quick_training"]["epochs"] = args.epochs
        config["large_scale"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
        config["quick_training"]["batch_size"] = args.batch_size
        config["large_scale"]["batch_size"] = args.batch_size
    if args.distributed:
        config["distributed"]["enabled"] = True

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save config for reproducibility
    config_save_path = os.path.join(args.output_dir, "training_config.json")
    with open(config_save_path, 'w') as f:
        json.dump(config, f, indent=2)
    logger.info(f"Config saved to {config_save_path}")

    # Run pipeline
    if args.mode == "quick":
        run_quick_pipeline(args.output_dir, config)
    elif args.mode == "full":
        if not args.data_dir:
            logger.error("--data_dir required for full mode")
            sys.exit(1)
        run_full_pipeline(args.data_dir, args.output_dir, config)
    elif args.mode == "large":
        if not args.data_dir:
            logger.error("--data_dir required for large mode")
            sys.exit(1)
        run_large_scale_pipeline(args.data_dir, args.output_dir, config)
    elif args.mode == "pretrained":
        run_pretrained_pipeline(args.output_dir, config)


if __name__ == "__main__":
    main()
