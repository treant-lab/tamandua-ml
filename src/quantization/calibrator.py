"""
Calibration dataset management for static quantization.

Static quantization requires running the model on representative data
to collect activation statistics (min/max ranges) for quantization.

This module provides:
- CalibrationDataset: Wrapper for calibration data
- Calibrator: Manages calibration process
- Data loading utilities for malware/goodware samples
"""

import random
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np
import structlog
import torch
from torch.utils.data import Dataset, DataLoader

from src.preprocessing.binary_to_image import binary_to_image

logger = structlog.get_logger()


class CalibrationDataset(Dataset):
    """
    Dataset for static quantization calibration.

    Loads a representative subset of training/validation data
    to calibrate quantization parameters.

    For Malware-SMELL: Loads binary files and converts to images
    For ByteTransformer: Loads binary files and tokenizes
    """

    def __init__(
        self,
        data_paths: List[Path],
        labels: Optional[List[int]] = None,
        model_type: str = "smell",
        image_size: int = 64,
        max_seq_len: int = 512,
        max_samples: int = 100,
    ):
        """
        Initialize calibration dataset.

        Args:
            data_paths: List of paths to binary files
            labels: Optional labels (for balanced sampling)
            model_type: "smell" (CNN) or "transformer"
            image_size: Image size for SMELL model
            max_seq_len: Max sequence length for transformer
            max_samples: Maximum samples to include
        """
        self.data_paths = data_paths[:max_samples]
        self.labels = labels[:max_samples] if labels else None
        self.model_type = model_type
        self.image_size = image_size
        self.max_seq_len = max_seq_len

        logger.info(
            "CalibrationDataset initialized",
            samples=len(self.data_paths),
            model_type=model_type,
        )

    def __len__(self) -> int:
        return len(self.data_paths)

    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, int]]:
        """
        Load and preprocess a sample.

        Returns:
            For SMELL: [3, H, W] image tensor
            For Transformer: [seq_len] token IDs
        """
        path = self.data_paths[idx]

        try:
            # Read binary file
            with open(path, "rb") as f:
                binary_data = f.read()

            if self.model_type == "smell":
                # Convert to image
                image = binary_to_image(binary_data, size=self.image_size)
                # Convert to tensor [3, H, W] (repeat grayscale to RGB)
                tensor = torch.from_numpy(image).float().unsqueeze(0)
                tensor = tensor.repeat(3, 1, 1)
                return tensor

            elif self.model_type == "transformer":
                # Tokenize bytes
                tokens = self._tokenize_bytes(binary_data)
                return torch.tensor(tokens, dtype=torch.long)

            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")

        except Exception as e:
            logger.warning(
                "Failed to load calibration sample",
                path=str(path),
                error=str(e),
            )
            # Return dummy data on failure
            if self.model_type == "smell":
                return torch.zeros(3, self.image_size, self.image_size)
            else:
                return torch.zeros(self.max_seq_len, dtype=torch.long)

    def _tokenize_bytes(self, binary_data: bytes) -> List[int]:
        """
        Tokenize binary data for transformer.

        Simple byte-level tokenization:
        - CLS token (256) at start
        - Raw bytes (0-255)
        - PAD token (257) for padding
        """
        CLS_TOKEN = 256
        PAD_TOKEN = 257

        # Convert bytes to list of ints
        tokens = [CLS_TOKEN] + list(binary_data[: self.max_seq_len - 1])

        # Pad to max_seq_len
        if len(tokens) < self.max_seq_len:
            tokens += [PAD_TOKEN] * (self.max_seq_len - len(tokens))

        return tokens[: self.max_seq_len]

    @classmethod
    def from_directory(
        cls,
        data_dir: Union[str, Path],
        model_type: str = "smell",
        max_samples: int = 100,
        balanced: bool = True,
        **kwargs,
    ) -> "CalibrationDataset":
        """
        Create calibration dataset from directory.

        Expected structure:
            data_dir/
                malicious/
                    sample1.exe
                    sample2.dll
                benign/
                    sample1.exe
                    sample2.dll

        Args:
            data_dir: Root directory containing malicious/ and benign/
            model_type: "smell" or "transformer"
            max_samples: Maximum total samples
            balanced: If True, balance malicious/benign samples
            **kwargs: Additional args for CalibrationDataset
        """
        data_dir = Path(data_dir)

        malicious_dir = data_dir / "malicious"
        benign_dir = data_dir / "benign"

        paths = []
        labels = []

        # Load malicious samples
        if malicious_dir.exists():
            mal_files = list(malicious_dir.glob("*"))
            if balanced:
                mal_files = mal_files[: max_samples // 2]
            paths.extend(mal_files)
            labels.extend([1] * len(mal_files))

        # Load benign samples
        if benign_dir.exists():
            ben_files = list(benign_dir.glob("*"))
            if balanced:
                ben_files = ben_files[: max_samples // 2]
            paths.extend(ben_files)
            labels.extend([0] * len(ben_files))

        # Shuffle
        combined = list(zip(paths, labels))
        random.shuffle(combined)
        paths, labels = zip(*combined) if combined else ([], [])

        logger.info(
            "Loaded calibration data from directory",
            total_samples=len(paths),
            malicious=sum(labels),
            benign=len(labels) - sum(labels),
        )

        return cls(
            data_paths=list(paths),
            labels=list(labels),
            model_type=model_type,
            max_samples=max_samples,
            **kwargs,
        )


class Calibrator:
    """
    Manages the calibration process for static quantization.

    Usage:
        calibrator = Calibrator(model, calibration_dataset)
        calibrator.calibrate(num_batches=10)
        stats = calibrator.get_statistics()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        dataset: CalibrationDataset,
        batch_size: int = 16,
    ):
        """
        Initialize calibrator.

        Args:
            model: PyTorch model (must be in eval mode with qconfig set)
            dataset: CalibrationDataset
            batch_size: Batch size for calibration
        """
        self.model = model
        self.dataset = dataset
        self.batch_size = batch_size

        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,  # Single worker for stability
        )

        self.activation_stats: dict = {}
        self.weight_stats: dict = {}

    def calibrate(self, num_batches: Optional[int] = None) -> None:
        """
        Run calibration by passing data through the model.

        Args:
            num_batches: Number of batches to use (None = all)
        """
        logger.info(
            "Starting calibration",
            total_batches=len(self.loader),
            use_batches=num_batches or len(self.loader),
        )

        self.model.eval()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.loader):
                if num_batches and batch_idx >= num_batches:
                    break

                # Forward pass (observers collect stats)
                try:
                    self.model(batch)
                except Exception as e:
                    logger.warning(
                        "Calibration batch failed",
                        batch_idx=batch_idx,
                        error=str(e),
                    )
                    continue

                if (batch_idx + 1) % 10 == 0:
                    logger.debug(
                        "Calibration progress",
                        batch=batch_idx + 1,
                        total=num_batches or len(self.loader),
                    )

        logger.info("Calibration complete")

    def get_statistics(self) -> dict:
        """
        Extract calibration statistics from observers.

        Returns:
            Dict with per-layer min/max activation ranges
        """
        stats = {}

        for name, module in self.model.named_modules():
            if hasattr(module, "activation_post_process"):
                observer = module.activation_post_process
                if hasattr(observer, "min_val") and hasattr(observer, "max_val"):
                    stats[name] = {
                        "min": float(observer.min_val),
                        "max": float(observer.max_val),
                    }

        return stats

    def print_statistics(self) -> None:
        """Print calibration statistics."""
        stats = self.get_statistics()

        print("\n" + "=" * 60)
        print("CALIBRATION STATISTICS")
        print("=" * 60)

        for layer_name, layer_stats in stats.items():
            print(f"\n{layer_name}:")
            print(f"  Min: {layer_stats['min']:.4f}")
            print(f"  Max: {layer_stats['max']:.4f}")
            print(f"  Range: {layer_stats['max'] - layer_stats['min']:.4f}")

        print("\n" + "=" * 60 + "\n")


def create_calibration_loader(
    data_dir: Union[str, Path],
    model_type: str = "smell",
    num_samples: int = 100,
    batch_size: int = 16,
    **kwargs,
) -> DataLoader:
    """
    Convenience function to create calibration DataLoader.

    Args:
        data_dir: Directory containing malicious/ and benign/ subdirs
        model_type: "smell" or "transformer"
        num_samples: Number of calibration samples
        batch_size: Batch size
        **kwargs: Additional args for CalibrationDataset

    Returns:
        DataLoader ready for calibration
    """
    dataset = CalibrationDataset.from_directory(
        data_dir=data_dir,
        model_type=model_type,
        max_samples=num_samples,
        **kwargs,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return loader
