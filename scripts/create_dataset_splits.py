#!/usr/bin/env python3
"""
Dataset Splitting Script with Stratified Sampling.

Creates train/val/test splits from a raw dataset with:
- Stratified sampling by malware family
- Class balancing (50/50 malware/goodware)
- Configurable split ratios
- Reproducible random seeds
- Metadata preservation

Supports two modes:
1. Split raw dataset (malware/ + goodware/ directories)
2. Re-split existing dataset with different ratios

Usage:
    # Create splits from raw dataset
    python create_dataset_splits.py \\
        --input data/raw \\
        --output data/production \\
        --train 0.7 --val 0.15 --test 0.15

    # Re-split with different ratios
    python create_dataset_splits.py \\
        --input data/production \\
        --output data/production_v2 \\
        --train 0.8 --val 0.1 --test 0.1 \\
        --resplit

    # Split with specific random seed
    python create_dataset_splits.py \\
        --input data/raw \\
        --output data/production \\
        --seed 42
"""

import argparse
import hashlib
import json
import logging
import random
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SampleInfo:
    """Information about a dataset sample."""
    sha256: str
    file_path: str
    label: str  # "malware" or "goodware"
    family: Optional[str] = None
    file_size: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class DatasetSplitter:
    """
    Creates stratified train/val/test splits for malware detection.

    Features:
    - Stratified sampling by malware family
    - Class balancing
    - Reproducible splits
    - Metadata preservation
    - Copy or symlink modes
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        copy_files: bool = True,
        balance_classes: bool = True,
    ):
        """
        Initialize the splitter.

        Args:
            input_dir: Input dataset directory
            output_dir: Output directory for splits
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            seed: Random seed for reproducibility
            copy_files: Copy files (vs symlink)
            balance_classes: Balance malware/goodware classes
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)

        # Validate ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 0.001:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total_ratio})")

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.copy_files = copy_files
        self.balance_classes = balance_classes

        # Set random seed
        random.seed(seed)

        # Create output directories
        self.train_dir = self.output_dir / "train"
        self.val_dir = self.output_dir / "val"
        self.test_dir = self.output_dir / "test"

        for d in [self.train_dir, self.val_dir, self.test_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Track samples
        self.malware_samples: List[SampleInfo] = []
        self.goodware_samples: List[SampleInfo] = []
        self.family_distribution: Dict[str, List[SampleInfo]] = defaultdict(list)

        # Statistics
        self.stats = {
            "total_malware": 0,
            "total_goodware": 0,
            "train_samples": 0,
            "val_samples": 0,
            "test_samples": 0,
            "families": 0,
        }

    def load_samples_from_directory(self, directory: Path, label: str) -> List[SampleInfo]:
        """
        Load samples from a directory.

        Args:
            directory: Directory containing .bin files
            label: "malware" or "goodware"

        Returns:
            List of SampleInfo objects
        """
        if not directory.exists():
            logger.warning(f"Directory not found: {directory}")
            return []

        samples = []
        metadata_dir = directory / "metadata"

        logger.info(f"Loading {label} samples from {directory}...")

        for file_path in directory.glob("*.bin"):
            sha256 = file_path.stem

            # Try to load metadata if available
            metadata_file = metadata_dir / f"{sha256}.json"
            metadata = {}
            family = None

            if metadata_file.exists():
                try:
                    with open(metadata_file) as f:
                        metadata = json.load(f)
                        family = metadata.get("signature") or metadata.get("family")
                except Exception as e:
                    logger.debug(f"Failed to load metadata for {sha256}: {e}")

            sample = SampleInfo(
                sha256=sha256,
                file_path=str(file_path),
                label=label,
                family=family,
                file_size=file_path.stat().st_size,
                metadata=metadata,
            )

            samples.append(sample)

            # Track by family for malware
            if label == "malware" and family:
                self.family_distribution[family].append(sample)

        logger.info(f"Loaded {len(samples)} {label} samples")
        return samples

    def load_samples_from_manifest(self, manifest_path: Path) -> Tuple[List[SampleInfo], List[SampleInfo]]:
        """
        Load samples from a dataset manifest.

        Args:
            manifest_path: Path to manifest.json

        Returns:
            (malware_samples, goodware_samples)
        """
        logger.info(f"Loading samples from manifest: {manifest_path}")

        malware_samples = []
        goodware_samples = []

        with open(manifest_path) as f:
            manifest = json.load(f)

        # Load from all splits
        for split_name, samples in manifest.get("splits", {}).items():
            for sample_data in samples:
                sha256 = sample_data["sha256"]
                label = sample_data.get("label", "unknown")

                # Try to find the file
                file_path = None
                for search_dir in [self.input_dir / "malware",
                                  self.input_dir / "goodware",
                                  self.input_dir / split_name]:
                    candidate = search_dir / f"{sha256}.bin"
                    if candidate.exists():
                        file_path = candidate
                        break

                if not file_path:
                    logger.warning(f"File not found for {sha256}")
                    continue

                sample = SampleInfo(
                    sha256=sha256,
                    file_path=str(file_path),
                    label=label,
                    family=sample_data.get("family"),
                    file_size=sample_data.get("file_size", 0),
                    metadata=sample_data,
                )

                if label == "malware":
                    malware_samples.append(sample)
                    if sample.family:
                        self.family_distribution[sample.family].append(sample)
                else:
                    goodware_samples.append(sample)

        logger.info(f"Loaded {len(malware_samples)} malware, {len(goodware_samples)} goodware from manifest")
        return malware_samples, goodware_samples

    def load_samples(self) -> None:
        """Load all samples from input directory."""
        logger.info("=" * 60)
        logger.info("Loading samples...")
        logger.info("=" * 60)

        # Check if manifest exists
        manifest_path = self.input_dir / "manifest.json"
        if manifest_path.exists():
            self.malware_samples, self.goodware_samples = self.load_samples_from_manifest(manifest_path)
        else:
            # Load from raw directories
            malware_dir = self.input_dir / "malware"
            goodware_dir = self.input_dir / "goodware"

            self.malware_samples = self.load_samples_from_directory(malware_dir, "malware")
            self.goodware_samples = self.load_samples_from_directory(goodware_dir, "goodware")

        self.stats["total_malware"] = len(self.malware_samples)
        self.stats["total_goodware"] = len(self.goodware_samples)
        self.stats["families"] = len(self.family_distribution)

        logger.info(f"\nTotal samples loaded:")
        logger.info(f"  Malware:  {self.stats['total_malware']}")
        logger.info(f"  Goodware: {self.stats['total_goodware']}")
        logger.info(f"  Families: {self.stats['families']}")

    def balance_classes(self) -> None:
        """Balance malware and goodware classes."""
        if not self.balance_classes:
            return

        min_samples = min(len(self.malware_samples), len(self.goodware_samples))

        if min_samples == 0:
            logger.error("Cannot balance: one class has no samples")
            return

        logger.info(f"\nBalancing classes to {min_samples} samples each...")

        # Randomly sample to balance
        if len(self.malware_samples) > min_samples:
            self.malware_samples = random.sample(self.malware_samples, min_samples)

        if len(self.goodware_samples) > min_samples:
            self.goodware_samples = random.sample(self.goodware_samples, min_samples)

        logger.info(f"Balanced dataset: {len(self.malware_samples)} malware, {len(self.goodware_samples)} goodware")

    def create_stratified_split(self, samples: List[SampleInfo], by_family: bool = False) -> Tuple[List, List, List]:
        """
        Create stratified train/val/test split.

        Args:
            samples: List of samples to split
            by_family: Whether to stratify by family

        Returns:
            (train_samples, val_samples, test_samples)
        """
        if not by_family:
            # Simple random split
            random.shuffle(samples)
            n = len(samples)
            train_end = int(n * self.train_ratio)
            val_end = train_end + int(n * self.val_ratio)

            return (
                samples[:train_end],
                samples[train_end:val_end],
                samples[val_end:],
            )

        # Stratified split by family
        train_samples = []
        val_samples = []
        test_samples = []

        # Group by family
        family_groups = defaultdict(list)
        for sample in samples:
            family = sample.family or "unknown"
            family_groups[family].append(sample)

        # Split each family proportionally
        for family, family_samples in family_groups.items():
            random.shuffle(family_samples)
            n = len(family_samples)

            if n < 3:
                # Too few samples, put all in train
                train_samples.extend(family_samples)
                continue

            train_end = int(n * self.train_ratio)
            val_end = train_end + int(n * self.val_ratio)

            train_samples.extend(family_samples[:train_end])
            val_samples.extend(family_samples[train_end:val_end])
            test_samples.extend(family_samples[val_end:])

        return train_samples, val_samples, test_samples

    def copy_or_link_file(self, src: Path, dst: Path) -> None:
        """Copy or symlink a file."""
        dst.parent.mkdir(parents=True, exist_ok=True)

        if self.copy_files:
            shutil.copy2(src, dst)
        else:
            # Create symlink
            try:
                if dst.exists():
                    dst.unlink()
                dst.symlink_to(src.resolve())
            except OSError:
                # Symlink not supported, fallback to copy
                shutil.copy2(src, dst)

    def create_splits(self) -> Dict[str, List[SampleInfo]]:
        """
        Create train/val/test splits.

        Returns:
            Dict with split names and sample lists
        """
        logger.info("\n" + "=" * 60)
        logger.info("Creating splits...")
        logger.info("=" * 60)

        # Split malware (stratified by family)
        logger.info("Splitting malware samples (stratified by family)...")
        train_malware, val_malware, test_malware = self.create_stratified_split(
            self.malware_samples,
            by_family=True
        )

        # Split goodware (random)
        logger.info("Splitting goodware samples (random)...")
        train_goodware, val_goodware, test_goodware = self.create_stratified_split(
            self.goodware_samples,
            by_family=False
        )

        # Combine and shuffle
        train_samples = train_malware + train_goodware
        val_samples = val_malware + val_goodware
        test_samples = test_malware + test_goodware

        random.shuffle(train_samples)
        random.shuffle(val_samples)
        random.shuffle(test_samples)

        self.stats["train_samples"] = len(train_samples)
        self.stats["val_samples"] = len(val_samples)
        self.stats["test_samples"] = len(test_samples)

        logger.info(f"\nSplit statistics:")
        logger.info(f"  Train: {len(train_samples)} samples ({len(train_malware)} malware, {len(train_goodware)} goodware)")
        logger.info(f"  Val:   {len(val_samples)} samples ({len(val_malware)} malware, {len(val_goodware)} goodware)")
        logger.info(f"  Test:  {len(test_samples)} samples ({len(test_malware)} malware, {len(test_goodware)} goodware)")

        # Copy files to split directories
        logger.info("\nCopying files to split directories...")

        for split_name, samples in [
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples),
        ]:
            split_dir = self.output_dir / split_name
            logger.info(f"  {split_name}: copying {len(samples)} files...")

            for sample in samples:
                src_path = Path(sample.file_path)
                dst_path = split_dir / f"{sample.sha256}.bin"
                self.copy_or_link_file(src_path, dst_path)

        logger.info("Files copied successfully")

        return {
            "train": train_samples,
            "val": val_samples,
            "test": test_samples,
        }

    def generate_manifest(self, splits: Dict[str, List[SampleInfo]]) -> None:
        """Generate dataset manifest."""
        logger.info("\nGenerating manifest...")

        manifest = {
            "version": "1.0.0",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "description": "Stratified train/val/test split for malware detection",
            "split_config": {
                "train_ratio": self.train_ratio,
                "val_ratio": self.val_ratio,
                "test_ratio": self.test_ratio,
                "seed": self.seed,
                "balanced": self.balance_classes,
            },
            "statistics": {
                "total_samples": sum(len(v) for v in splits.values()),
                "train_samples": len(splits["train"]),
                "val_samples": len(splits["val"]),
                "test_samples": len(splits["test"]),
                "malware_families": len(self.family_distribution),
                "family_distribution": {
                    family: len(samples)
                    for family, samples in self.family_distribution.items()
                },
            },
            "splits": {},
        }

        # Add sample details for each split
        for split_name, samples in splits.items():
            manifest["splits"][split_name] = []

            for sample in samples:
                entry = {
                    "sha256": sample.sha256,
                    "label": sample.label,
                    "file_size": sample.file_size,
                }

                if sample.family:
                    entry["family"] = sample.family

                # Add any additional metadata
                for key in ["file_type", "tags", "signature", "detection_rate", "is_signed", "signer"]:
                    if key in sample.metadata:
                        entry[key] = sample.metadata[key]

                manifest["splits"][split_name].append(entry)

        # Save manifest
        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Manifest saved to {manifest_path}")

        # Also save summary
        summary_path = self.output_dir / "split_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
                "families": len(self.family_distribution),
                "seed": self.seed,
            }, f, indent=2)

        logger.info(f"Summary saved to {summary_path}")

    def run(self) -> None:
        """Execute the splitting pipeline."""
        try:
            logger.info("=" * 60)
            logger.info("DATASET SPLITTING PIPELINE")
            logger.info("=" * 60)
            logger.info(f"Input:  {self.input_dir}")
            logger.info(f"Output: {self.output_dir}")
            logger.info(f"Splits: train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio}")
            logger.info(f"Seed:   {self.seed}")
            logger.info("=" * 60 + "\n")

            # Load samples
            self.load_samples()

            # Balance classes
            if self.balance_classes:
                self.balance_classes()

            # Create splits
            splits = self.create_splits()

            # Generate manifest
            self.generate_manifest(splits)

            # Success
            logger.info("\n" + "=" * 60)
            logger.info("SPLITTING COMPLETE")
            logger.info("=" * 60)
            logger.info(f"Output directory: {self.output_dir}")
            logger.info(f"Train samples: {self.stats['train_samples']}")
            logger.info(f"Val samples:   {self.stats['val_samples']}")
            logger.info(f"Test samples:  {self.stats['test_samples']}")
            logger.info("=" * 60 + "\n")

        except Exception as e:
            logger.error(f"Splitting failed: {e}", exc_info=True)
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Create stratified train/val/test splits",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Create splits from raw dataset
    python create_dataset_splits.py \\
        --input data/raw \\
        --output data/production

    # Custom split ratios
    python create_dataset_splits.py \\
        --input data/raw \\
        --output data/production \\
        --train 0.8 --val 0.1 --test 0.1

    # Re-split existing dataset
    python create_dataset_splits.py \\
        --input data/production \\
        --output data/production_v2 \\
        --resplit

    # Use symlinks instead of copying
    python create_dataset_splits.py \\
        --input data/raw \\
        --output data/production \\
        --symlink
        """
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input dataset directory"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for splits"
    )
    parser.add_argument(
        "--train",
        type=float,
        default=0.7,
        help="Training set ratio (default: 0.7)"
    )
    parser.add_argument(
        "--val",
        type=float,
        default=0.15,
        help="Validation set ratio (default: 0.15)"
    )
    parser.add_argument(
        "--test",
        type=float,
        default=0.15,
        help="Test set ratio (default: 0.15)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Create symlinks instead of copying files"
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="Don't balance malware/goodware classes"
    )

    args = parser.parse_args()

    splitter = DatasetSplitter(
        input_dir=args.input,
        output_dir=args.output,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        seed=args.seed,
        copy_files=not args.symlink,
        balance_classes=not args.no_balance,
    )

    splitter.run()


if __name__ == "__main__":
    main()
