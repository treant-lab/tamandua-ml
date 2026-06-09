#!/usr/bin/env python3
"""
Dataset classes for Malware-SMELL training.

Provides:
- MalwareDataset: Loads binary samples and converts to images
- PairDataset: Creates pairs for contrastive learning
- get_dataloaders: Creates balanced train/val/test splits
"""

import os
import random
from typing import Tuple, List, Optional, Callable

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from torchvision import transforms

# Import from preprocessing module
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing.binary_to_image import binary_to_image, binary_to_grayscale_image


class MalwareDataset(Dataset):
    """
    PyTorch Dataset for loading malware and goodware binary samples.

    Converts binary files to grayscale images for model input.
    Supports class balancing through weighted sampling.
    """

    def __init__(
        self,
        root_dir: str,
        image_size: int = 64,
        transform: Optional[Callable] = None,
        balance_classes: bool = True,
        max_samples_per_class: Optional[int] = None,
    ):
        """
        Initialize dataset.

        Args:
            root_dir: Directory containing malware/ and goodware/ subdirectories
            image_size: Size of output images (width and height)
            transform: Optional torchvision transform
            balance_classes: If True, balance classes during sampling
            max_samples_per_class: Maximum samples per class (for quick training)
        """
        self.root_dir = root_dir
        self.image_size = image_size
        self.transform = transform
        self.balance_classes = balance_classes

        self.samples: List[Tuple[str, int]] = []
        self._load_samples(max_samples_per_class)

        # Calculate class weights for balanced sampling
        self.class_counts = self._count_classes()
        self.sample_weights = self._compute_sample_weights()

    def _load_samples(self, max_samples: Optional[int] = None):
        """Load file paths and labels."""
        malware_path = os.path.join(self.root_dir, 'malware')
        goodware_path = os.path.join(self.root_dir, 'goodware')

        malware_samples = []
        goodware_samples = []

        # Valid extensions for binary files
        valid_extensions = {'.bin', '.exe', '.dll', '.bytes', '.dat', '.so', '.dylib'}

        # Load malware samples (label=1)
        if os.path.exists(malware_path):
            for filename in sorted(os.listdir(malware_path)):
                ext = os.path.splitext(filename)[1].lower()
                if ext in valid_extensions or not ext:  # Include files without extension
                    filepath = os.path.join(malware_path, filename)
                    if os.path.isfile(filepath):
                        malware_samples.append((filepath, 1))
        else:
            print(f"Warning: Malware directory not found at {malware_path}")

        # Load goodware samples (label=0)
        if os.path.exists(goodware_path):
            for filename in sorted(os.listdir(goodware_path)):
                ext = os.path.splitext(filename)[1].lower()
                if ext in valid_extensions or not ext:
                    filepath = os.path.join(goodware_path, filename)
                    if os.path.isfile(filepath):
                        goodware_samples.append((filepath, 0))
        else:
            print(f"Warning: Goodware directory not found at {goodware_path}")

        # Apply max_samples limit per class
        if max_samples is not None:
            malware_samples = malware_samples[:max_samples]
            goodware_samples = goodware_samples[:max_samples]

        self.samples = goodware_samples + malware_samples

        # Shuffle to mix classes
        random.shuffle(self.samples)

        print(f"Loaded {len(self.samples)} samples: "
              f"{len(malware_samples)} malware, {len(goodware_samples)} goodware")

    def _count_classes(self) -> dict:
        """Count samples per class."""
        counts = {0: 0, 1: 0}
        for _, label in self.samples:
            counts[label] += 1
        return counts

    def _compute_sample_weights(self) -> List[float]:
        """Compute weights for balanced sampling."""
        if not self.balance_classes:
            return [1.0] * len(self.samples)

        total = len(self.samples)
        weights = []
        for _, label in self.samples:
            class_count = self.class_counts[label]
            # Inverse class frequency
            weight = total / (2.0 * class_count) if class_count > 0 else 1.0
            weights.append(weight)
        return weights

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample by index."""
        file_path, label = self.samples[idx]

        try:
            with open(file_path, 'rb') as f:
                binary_data = f.read()

            # Convert to grayscale image
            img_array = binary_to_grayscale_image(binary_data, self.image_size)
            image = Image.fromarray(img_array).convert('L')

            if self.transform:
                image = self.transform(image)
            else:
                # Default transform
                default_transform = transforms.Compose([
                    transforms.Resize((self.image_size, self.image_size)),
                    transforms.ToTensor(),
                ])
                image = default_transform(image)

            return image, label

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return zero tensor with error label
            return torch.zeros((1, self.image_size, self.image_size)), -1

    def get_sampler(self) -> WeightedRandomSampler:
        """Get weighted sampler for balanced training."""
        return WeightedRandomSampler(
            weights=self.sample_weights,
            num_samples=len(self.samples),
            replacement=True
        )


class PairDataset(Dataset):
    """
    Dataset that generates pairs of samples for contrastive learning.

    Creates both positive pairs (same class) and negative pairs (different class).
    """

    def __init__(
        self,
        base_dataset: MalwareDataset,
        pairs_per_sample: int = 2,
    ):
        """
        Initialize pair dataset.

        Args:
            base_dataset: Underlying MalwareDataset
            pairs_per_sample: Number of pairs to generate per sample
        """
        self.base_dataset = base_dataset
        self.pairs_per_sample = pairs_per_sample

        # Group samples by class for efficient pair generation
        self.class_indices = {0: [], 1: []}
        for i, (_, label) in enumerate(base_dataset.samples):
            if label in self.class_indices:
                self.class_indices[label].append(i)

    def __len__(self) -> int:
        return len(self.base_dataset) * self.pairs_per_sample

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Get a pair of samples.

        Returns:
            (image1, image2, pair_label) where pair_label is 0 for same class, 1 for different
        """
        # Determine base sample
        base_idx = idx // self.pairs_per_sample
        pair_num = idx % self.pairs_per_sample

        img1, label1 = self.base_dataset[base_idx]

        # Alternate between positive and negative pairs
        if pair_num % 2 == 0 and len(self.class_indices[label1]) > 1:
            # Positive pair (same class)
            candidates = [i for i in self.class_indices[label1] if i != base_idx]
            if candidates:
                pair_idx = random.choice(candidates)
                img2, _ = self.base_dataset[pair_idx]
                pair_label = 0  # Same class
            else:
                # Fallback to negative pair
                other_class = 1 - label1
                pair_idx = random.choice(self.class_indices[other_class])
                img2, _ = self.base_dataset[pair_idx]
                pair_label = 1
        else:
            # Negative pair (different class)
            other_class = 1 - label1
            if self.class_indices[other_class]:
                pair_idx = random.choice(self.class_indices[other_class])
                img2, _ = self.base_dataset[pair_idx]
                pair_label = 1  # Different class
            else:
                # Fallback to positive pair
                candidates = [i for i in self.class_indices[label1] if i != base_idx]
                pair_idx = random.choice(candidates) if candidates else base_idx
                img2, _ = self.base_dataset[pair_idx]
                pair_label = 0

        return img1, img2, pair_label


def get_dataloaders(
    root_dir: str,
    image_size: int = 64,
    batch_size: int = 32,
    num_workers: int = 4,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    transform: Optional[Callable] = None,
    balance_classes: bool = True,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders.

    Args:
        root_dir: Directory containing malware/ and goodware/ subdirectories
        image_size: Size of output images
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes
        train_ratio: Proportion of data for training
        validation_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
        transform: Optional transform (default normalization applied if None)
        balance_classes: Whether to use balanced sampling
        max_samples_per_class: Maximum samples per class

    Returns:
        (train_loader, val_loader, test_loader)
    """
    assert abs(train_ratio + validation_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    # Default transform with normalization
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    # Create full dataset
    full_dataset = MalwareDataset(
        root_dir=root_dir,
        image_size=image_size,
        transform=transform,
        balance_classes=balance_classes,
        max_samples_per_class=max_samples_per_class,
    )

    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(validation_ratio * total_size)
    test_size = total_size - train_size - val_size

    # Random split
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create DataLoaders
    # Use weighted sampler for training if balancing
    if balance_classes and hasattr(full_dataset, 'sample_weights'):
        # Get weights for training subset
        train_indices = train_dataset.indices
        train_weights = [full_dataset.sample_weights[i] for i in train_indices]
        train_sampler = WeightedRandomSampler(
            weights=train_weights,
            num_samples=len(train_indices),
            replacement=True
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"Created DataLoaders: {len(train_dataset)} train, "
          f"{len(val_dataset)} val, {len(test_dataset)} test samples")

    return train_loader, val_loader, test_loader


def create_quick_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    max_samples: int = 500,
    image_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create minimal dataloaders for quick training/testing.

    Args:
        data_dir: Directory with malware/ and goodware/ subdirectories
        batch_size: Batch size
        max_samples: Maximum total samples (split between classes)
        image_size: Image size

    Returns:
        (train_loader, val_loader)
    """
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    dataset = MalwareDataset(
        root_dir=data_dir,
        image_size=image_size,
        transform=transform,
        max_samples_per_class=max_samples // 2,
    )

    # 80/20 split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Safe for Windows
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader


if __name__ == '__main__':
    # Test the dataset
    import tempfile

    # Create temporary test data
    with tempfile.TemporaryDirectory() as tmpdir:
        malware_dir = os.path.join(tmpdir, 'malware')
        goodware_dir = os.path.join(tmpdir, 'goodware')
        os.makedirs(malware_dir)
        os.makedirs(goodware_dir)

        # Create test files
        for i in range(5):
            with open(os.path.join(malware_dir, f'mal_{i}.bin'), 'wb') as f:
                f.write(os.urandom(5000))
            with open(os.path.join(goodware_dir, f'good_{i}.bin'), 'wb') as f:
                f.write(os.urandom(5000))

        # Test dataset
        dataset = MalwareDataset(tmpdir, image_size=64)
        print(f"Dataset size: {len(dataset)}")

        # Test loading
        img, label = dataset[0]
        print(f"Sample shape: {img.shape}, label: {label}")

        # Test dataloader
        train_loader, val_loader, test_loader = get_dataloaders(
            tmpdir, batch_size=2, num_workers=0
        )

        for batch in train_loader:
            images, labels = batch
            print(f"Batch shape: {images.shape}, labels: {labels}")
            break

        print("Dataset test passed!")
