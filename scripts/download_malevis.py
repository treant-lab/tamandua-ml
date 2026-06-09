#!/usr/bin/env python3
"""
MaleVis Dataset Download Script.

Downloads the MaleVis malware visualization dataset:
- Large-scale malware visualization dataset
- Multiple visualization techniques (byte plots, entropy, etc.)
- Diverse malware families
- High-quality labeled samples

Dataset Details:
- Source: Academia/Research repositories
- Format: Images and metadata
- Size: Variable depending on subset

Note: MaleVis may require institutional access or manual download.
This script provides extraction and preparation utilities.

Usage:
    # Extract from manual download
    python download_malevis.py --input malevis.tar.gz --output data/malevis

    # Prepare for training
    python download_malevis.py --output data/malevis --prepare-for-training --create-splits

    # Generate synthetic dataset if MaleVis unavailable
    python download_malevis.py --output data/malevis --synthetic --count 5000
"""

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from PIL import Image
    import numpy as np
    from tqdm import tqdm
except ImportError:
    print("Error: Required libraries missing. Install with:")
    print("  pip install pillow numpy tqdm")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)

# MaleVis configuration
MALEVIS_EXPECTED_FAMILIES = 20
MALEVIS_MIN_SAMPLES = 1000

# Common malware families for synthetic generation
SYNTHETIC_FAMILIES = [
    "emotet", "trickbot", "qakbot", "dridex", "cobalt_strike",
    "ransomware_wannacry", "ransomware_ryuk", "ransomware_lockbit",
    "trojan_generic", "trojan_banker", "backdoor_generic",
    "miner_xmrig", "loader_generic", "stealer_redline",
    "botnet_mirai", "rootkit_generic", "downloader_generic",
    "adware_generic", "spyware_generic", "worm_generic"
]


class MaleVisDownloader:
    """
    Downloads and prepares the MaleVis malware visualization dataset.

    Features:
    - Archive extraction (tar.gz, zip)
    - Synthetic dataset generation (if real data unavailable)
    - Image to binary conversion
    - Dataset statistics
    - Train/val/test splitting
    """

    def __init__(self, output_dir: str):
        """
        Initialize the downloader.

        Args:
            output_dir: Output directory for dataset
        """
        self.output_dir = Path(output_dir)
        self.raw_dir = self.output_dir / "raw"
        self.processed_dir = self.output_dir / "processed"

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.stats = {
            "total_samples": 0,
            "families": defaultdict(int),
            "corrupted": [],
            "processed": 0,
        }

    def extract_archive(self, archive_path: str) -> bool:
        """
        Extract MaleVis archive (tar.gz or zip).

        Args:
            archive_path: Path to archive file

        Returns:
            True if successful
        """
        archive_path = Path(archive_path)

        if not archive_path.exists():
            logger.error(f"Archive not found: {archive_path}")
            return False

        logger.info(f"Extracting {archive_path} to {self.raw_dir}...")

        try:
            if archive_path.suffix == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as zf:
                    zf.extractall(self.raw_dir)
            elif archive_path.suffix in ['.gz', '.tgz', '.tar']:
                with tarfile.open(archive_path, 'r:*') as tf:
                    tf.extractall(self.raw_dir)
            else:
                logger.error(f"Unsupported archive format: {archive_path.suffix}")
                return False

            logger.info("Extraction complete")
            return True

        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return False

    def generate_synthetic_dataset(
        self,
        count: int = 5000,
        image_size: int = 64
    ) -> Dict:
        """
        Generate synthetic malware dataset with realistic characteristics.

        Creates binary patterns that mimic real malware:
        - High entropy regions (packed/encrypted code)
        - Structured regions (PE headers, strings)
        - API call patterns
        - Characteristic byte distributions per family

        Args:
            count: Number of samples to generate
            image_size: Size of binary visualizations

        Returns:
            Dataset statistics
        """
        logger.info(f"Generating synthetic malware dataset ({count} samples)...")
        logger.warning("NOTE: Synthetic data for development only. Train production model on real malware.")

        samples_per_family = count // len(SYNTHETIC_FAMILIES)

        for family in tqdm(SYNTHETIC_FAMILIES, desc="Generating families"):
            family_dir = self.processed_dir / family
            family_dir.mkdir(exist_ok=True)

            for i in range(samples_per_family):
                # Generate synthetic binary with family-specific characteristics
                binary_data = self._generate_family_sample(family, image_size)

                # Save as binary file
                sha256 = hashlib.sha256(binary_data).hexdigest()
                output_path = family_dir / f"{family}_{sha256[:16]}.bin"

                with open(output_path, 'wb') as f:
                    f.write(binary_data)

                self.stats["families"][family] += 1
                self.stats["processed"] += 1

        self.stats["total_samples"] = self.stats["processed"]

        # Save metadata
        metadata = {
            "dataset": "MaleVis-Synthetic",
            "version": "1.0",
            "source": "Synthetically generated",
            "total_samples": self.stats["total_samples"],
            "num_families": len(SYNTHETIC_FAMILIES),
            "families": dict(self.stats["families"]),
            "synthetic": True,
            "warning": "For development/testing only. Not suitable for production.",
        }

        metadata_path = self.output_dir / "malevis_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"\nSynthetic dataset generated:")
        logger.info(f"  Total samples: {self.stats['total_samples']}")
        logger.info(f"  Families: {len(self.stats['families'])}")

        return self.stats

    def _generate_family_sample(
        self,
        family: str,
        image_size: int
    ) -> bytes:
        """
        Generate a synthetic malware sample with family-specific characteristics.

        Args:
            family: Malware family name
            image_size: Target image size (determines binary size)

        Returns:
            Binary data
        """
        # Calculate binary size from image size
        binary_size = image_size * image_size

        # Initialize with random base
        data = bytearray(os.urandom(binary_size))

        # Family-specific patterns
        if "ransomware" in family:
            # High entropy (encryption)
            # Already random, add some structure
            self._add_pe_header(data)
            self._add_crypto_patterns(data)

        elif "trojan" in family or "backdoor" in family:
            # Moderate entropy, API calls
            self._add_pe_header(data)
            self._add_api_calls(data)
            self._add_strings(data, ["cmd.exe", "powershell", "http://"])

        elif "miner" in family:
            # Pool connection strings, crypto patterns
            self._add_pe_header(data)
            self._add_strings(data, ["stratum+tcp://", "wallet:", "pool."])
            self._add_crypto_patterns(data)

        elif "loader" in family or "downloader" in family:
            # HTTP patterns, download logic
            self._add_pe_header(data)
            self._add_strings(data, ["http://", "https://", "download", "urlmon"])

        elif "stealer" in family:
            # Browser data access patterns
            self._add_pe_header(data)
            self._add_strings(data, ["Chrome", "Firefox", "passwords", "cookies"])

        elif "botnet" in family:
            # C2 communication patterns
            self._add_pe_header(data)
            self._add_strings(data, ["bot", "cmd", "ddos", "syn"])

        else:
            # Generic malware
            self._add_pe_header(data)
            self._add_api_calls(data)

        return bytes(data)

    def _add_pe_header(self, data: bytearray) -> None:
        """Add PE header signature."""
        if len(data) >= 64:
            data[0:2] = b'MZ'  # DOS header
            data[60:64] = b'PE\x00\x00'  # PE signature offset

    def _add_crypto_patterns(self, data: bytearray) -> None:
        """Add cryptographic constant patterns."""
        # AES S-box values
        aes_sbox = bytes([
            0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5,
            0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76
        ])

        # Insert at random positions
        for _ in range(10):
            pos = random.randint(0, len(data) - len(aes_sbox) - 1)
            data[pos:pos+len(aes_sbox)] = aes_sbox

    def _add_api_calls(self, data: bytearray) -> None:
        """Add Windows API call patterns."""
        apis = [
            b"CreateFileA\x00",
            b"WriteFile\x00",
            b"VirtualAlloc\x00",
            b"CreateProcessA\x00",
            b"GetProcAddress\x00",
            b"LoadLibraryA\x00",
        ]

        for api in apis:
            if random.random() > 0.5:
                pos = random.randint(0, len(data) - len(api) - 1)
                data[pos:pos+len(api)] = api

    def _add_strings(self, data: bytearray, strings: List[str]) -> None:
        """Add string patterns."""
        for s in strings:
            if random.random() > 0.3:
                b = s.encode('utf-8') + b'\x00'
                pos = random.randint(0, len(data) - len(b) - 1)
                data[pos:pos+len(b)] = b

    def process_dataset(self, prepare_for_training: bool = False) -> Dict:
        """
        Process the raw MaleVis dataset.

        Args:
            prepare_for_training: If True, convert to binary format

        Returns:
            Dataset statistics
        """
        logger.info("Processing MaleVis dataset...")

        # Find all malware families
        family_dirs = [d for d in self.raw_dir.iterdir() if d.is_dir()]

        if not family_dirs:
            logger.warning(f"No family directories found in {self.raw_dir}")
            return self.stats

        logger.info(f"Found {len(family_dirs)} malware families")

        # Process each family
        for family_dir in tqdm(family_dirs, desc="Processing families"):
            family_name = family_dir.name.lower()

            # Find all image files
            images = list(family_dir.glob("*.png")) + list(family_dir.glob("*.jpg"))

            if not images:
                logger.warning(f"No images found in {family_name}")
                continue

            # Create output directory
            output_family_dir = self.processed_dir / family_name
            output_family_dir.mkdir(exist_ok=True)

            # Process each image
            for img_path in images:
                if prepare_for_training:
                    # Convert to binary
                    binary_data = self._convert_image_to_binary(img_path)

                    if binary_data:
                        output_path = output_family_dir / f"{img_path.stem}.bin"
                        with open(output_path, 'wb') as f:
                            f.write(binary_data)
                        self.stats["processed"] += 1
                    else:
                        self.stats["corrupted"].append(str(img_path))
                else:
                    # Copy image
                    output_path = output_family_dir / img_path.name
                    shutil.copy2(img_path, output_path)
                    self.stats["processed"] += 1

                self.stats["families"][family_name] += 1

            self.stats["total_samples"] += len(images)

        logger.info(f"\nProcessing complete:")
        logger.info(f"  Total samples: {self.stats['total_samples']}")
        logger.info(f"  Families: {len(self.stats['families'])}")
        logger.info(f"  Processed: {self.stats['processed']}")

        return self.stats

    def _convert_image_to_binary(self, image_path: Path) -> Optional[bytes]:
        """Convert visualization image to binary format."""
        try:
            img = Image.open(image_path).convert('L')
            img_array = np.array(img, dtype=np.uint8)
            return img_array.flatten().tobytes()
        except Exception as e:
            logger.warning(f"Failed to convert {image_path.name}: {e}")
            return None

    def create_splits(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42
    ) -> None:
        """Create stratified train/val/test splits."""
        import random
        random.seed(seed)

        logger.info("\nCreating train/val/test splits...")

        splits_dir = self.output_dir / "splits"
        train_dir = splits_dir / "train"
        val_dir = splits_dir / "val"
        test_dir = splits_dir / "test"

        for d in [train_dir, val_dir, test_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Process each family
        for family_dir in self.processed_dir.iterdir():
            if not family_dir.is_dir():
                continue

            family_name = family_dir.name
            samples = list(family_dir.glob("*"))
            random.shuffle(samples)

            n = len(samples)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            # Create family subdirectories
            for split_dir in [train_dir, val_dir, test_dir]:
                (split_dir / family_name).mkdir(exist_ok=True)

            # Copy to splits
            for i, sample in enumerate(samples):
                if i < train_end:
                    dest = train_dir / family_name / sample.name
                elif i < val_end:
                    dest = val_dir / family_name / sample.name
                else:
                    dest = test_dir / family_name / sample.name

                shutil.copy2(sample, dest)

        # Count samples
        train_count = sum(1 for _ in train_dir.rglob("*") if _.is_file())
        val_count = sum(1 for _ in val_dir.rglob("*") if _.is_file())
        test_count = sum(1 for _ in test_dir.rglob("*") if _.is_file())

        logger.info(f"Splits created:")
        logger.info(f"  Train: {train_count} samples")
        logger.info(f"  Val:   {val_count} samples")
        logger.info(f"  Test:  {test_count} samples")


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare MaleVis malware visualization dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for dataset")
    parser.add_argument("--input", "-i", type=str,
                        help="Path to downloaded archive (tar.gz or zip)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate synthetic dataset (for development)")
    parser.add_argument("--count", type=int, default=5000,
                        help="Number of synthetic samples to generate")
    parser.add_argument("--prepare-for-training", action="store_true",
                        help="Convert to binary format for training")
    parser.add_argument("--create-splits", action="store_true",
                        help="Create train/val/test splits")

    args = parser.parse_args()

    downloader = MaleVisDownloader(args.output)

    # Extract or generate
    if args.synthetic:
        logger.warning("\n" + "="*60)
        logger.warning("GENERATING SYNTHETIC DATASET")
        logger.warning("For development/testing only!")
        logger.warning("Train production models on real malware datasets")
        logger.warning("="*60 + "\n")

        stats = downloader.generate_synthetic_dataset(
            count=args.count,
            image_size=64
        )
    elif args.input:
        success = downloader.extract_archive(args.input)
        if not success:
            sys.exit(1)
        stats = downloader.process_dataset(prepare_for_training=args.prepare_for_training)
    else:
        logger.error("Must specify --input or --synthetic")
        sys.exit(1)

    if stats["total_samples"] == 0:
        logger.error("No samples found")
        sys.exit(1)

    # Create splits
    if args.create_splits:
        downloader.create_splits()

    logger.info("\n" + "="*60)
    logger.info("MaleVis dataset ready!")
    logger.info(f"Location: {downloader.output_dir}")
    logger.info(f"Samples: {stats['total_samples']}")
    logger.info(f"Families: {len(stats['families'])}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
