#!/usr/bin/env python3
"""
Malimg Dataset Download Script.

Downloads the Malimg dataset from Vision Research Lab (VRL):
- 9,339 malware samples (grayscale images)
- 25 malware families
- Image size: 32x32 to 1024x1024 pixels
- Format: PNG images of binary visualizations

Dataset Details:
- Source: Vision Research Lab, UC Santa Barbara
- Paper: "Malware Images: Visualization and Automatic Classification" (2011)
- URL: https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset
- Size: ~450MB compressed

Families included:
- Adialer.C, Agent.FYI, Allaple.A, Allaple.L, Alueron.gen!J
- Autorun.K, C2LOP.P, C2LOP.gen!g, Dialplatform.B, Dontovo.A
- Fakerean, Instantaccess, Lolyda.AA1, Lolyda.AA2, Lolyda.AA3
- Lolyda.AT, Malex.gen!J, Obfuscator.AD, Rbot!gen, Skintrim.N
- Swizzor.gen!E, Swizzor.gen!I, VB.AT, Wintrim.BX, Yuner.A

Usage:
    # Download from Kaggle (requires Kaggle API credentials)
    python download_malimg.py --output data/malimg --kaggle-credentials ~/.kaggle/kaggle.json

    # Or download manually and extract
    python download_malimg.py --input malimg.zip --output data/malimg --extract-only

    # Prepare for training (convert to binary format)
    python download_malimg.py --output data/malimg --prepare-for-training

Requirements:
    pip install kaggle pillow numpy tqdm
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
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

# Malimg dataset configuration
MALIMG_KAGGLE_DATASET = "keerthicheepurupalli/malimg-dataset"
MALIMG_EXPECTED_FAMILIES = 25
MALIMG_EXPECTED_SAMPLES = 9339

# Family name mapping (folder names to canonical names)
FAMILY_MAPPING = {
    "Adialer.C": "adialer",
    "Agent.FYI": "agent_fyi",
    "Allaple.A": "allaple_a",
    "Allaple.L": "allaple_l",
    "Alueron.gen!J": "alueron",
    "Autorun.K": "autorun",
    "C2LOP.P": "c2lop_p",
    "C2LOP.gen!g": "c2lop_gen",
    "Dialplatform.B": "dialplatform",
    "Dontovo.A": "dontovo",
    "Fakerean": "fakerean",
    "Instantaccess": "instantaccess",
    "Lolyda.AA1": "lolyda_aa1",
    "Lolyda.AA2": "lolyda_aa2",
    "Lolyda.AA3": "lolyda_aa3",
    "Lolyda.AT": "lolyda_at",
    "Malex.gen!J": "malex",
    "Obfuscator.AD": "obfuscator",
    "Rbot!gen": "rbot",
    "Skintrim.N": "skintrim",
    "Swizzor.gen!E": "swizzor_e",
    "Swizzor.gen!I": "swizzor_i",
    "VB.AT": "vb_at",
    "Wintrim.BX": "wintrim",
    "Yuner.A": "yuner",
}


class MalimgDownloader:
    """
    Downloads and prepares the Malimg malware image dataset.

    Features:
    - Kaggle API integration
    - Manual extraction support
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

    def download_from_kaggle(self, credentials_path: Optional[str] = None) -> bool:
        """
        Download Malimg dataset from Kaggle.

        Args:
            credentials_path: Path to kaggle.json credentials file

        Returns:
            True if successful
        """
        try:
            import kaggle
        except ImportError:
            logger.error("Kaggle library not installed. Install with: pip install kaggle")
            return False

        # Set credentials if provided
        if credentials_path:
            credentials_path = Path(credentials_path).expanduser()
            if credentials_path.exists():
                os.environ['KAGGLE_CONFIG_DIR'] = str(credentials_path.parent)
                logger.info(f"Using Kaggle credentials from {credentials_path}")
            else:
                logger.error(f"Credentials file not found: {credentials_path}")
                return False

        logger.info(f"Downloading Malimg dataset from Kaggle: {MALIMG_KAGGLE_DATASET}")
        logger.info("This may take several minutes (dataset is ~450MB)...")

        try:
            kaggle.api.dataset_download_files(
                MALIMG_KAGGLE_DATASET,
                path=str(self.raw_dir),
                unzip=True,
                quiet=False
            )
            logger.info("Download complete")
            return True

        except Exception as e:
            logger.error(f"Kaggle download failed: {e}")
            logger.info("\nAlternative: Download manually from:")
            logger.info(f"  https://www.kaggle.com/datasets/{MALIMG_KAGGLE_DATASET}")
            logger.info(f"Then extract to: {self.raw_dir}")
            return False

    def extract_manual_download(self, zip_path: str) -> bool:
        """
        Extract manually downloaded Malimg ZIP file.

        Args:
            zip_path: Path to downloaded ZIP file

        Returns:
            True if successful
        """
        zip_path = Path(zip_path)

        if not zip_path.exists():
            logger.error(f"ZIP file not found: {zip_path}")
            return False

        logger.info(f"Extracting {zip_path} to {self.raw_dir}...")

        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(self.raw_dir)
            logger.info("Extraction complete")
            return True

        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return False

    def convert_image_to_binary(self, image_path: Path) -> Optional[bytes]:
        """
        Convert malware image back to binary representation.

        Malimg images are grayscale visualizations of binaries.
        We convert them to a binary format suitable for training.

        Args:
            image_path: Path to PNG image

        Returns:
            Binary data or None if conversion fails
        """
        try:
            # Load image
            img = Image.open(image_path).convert('L')  # Grayscale
            img_array = np.array(img, dtype=np.uint8)

            # Flatten and convert to bytes
            binary_data = img_array.flatten().tobytes()

            return binary_data

        except Exception as e:
            logger.warning(f"Failed to convert {image_path.name}: {e}")
            return None

    def process_dataset(self, prepare_for_training: bool = False) -> Dict:
        """
        Process the raw Malimg dataset.

        Args:
            prepare_for_training: If True, convert images to binary format

        Returns:
            Dataset statistics
        """
        logger.info("Processing Malimg dataset...")

        # Find all malware families
        family_dirs = [d for d in self.raw_dir.iterdir() if d.is_dir()]

        if not family_dirs:
            # Try one level deeper (in case of nested structure)
            nested_dirs = list(self.raw_dir.glob("*/*/"))
            if nested_dirs:
                family_dirs = [d.parent for d in nested_dirs]
                family_dirs = list(set(family_dirs))

        if not family_dirs:
            logger.error(f"No family directories found in {self.raw_dir}")
            logger.info("Expected structure: raw/FamilyName/*.png")
            return self.stats

        logger.info(f"Found {len(family_dirs)} malware families")

        # Process each family
        for family_dir in tqdm(family_dirs, desc="Processing families"):
            family_name = family_dir.name
            canonical_name = FAMILY_MAPPING.get(family_name, family_name.lower())

            # Find all PNG images
            images = list(family_dir.glob("*.png"))

            if not images:
                logger.warning(f"No images found in {family_name}")
                continue

            # Create output directory
            output_family_dir = self.processed_dir / canonical_name
            output_family_dir.mkdir(exist_ok=True)

            # Process each image
            for img_path in images:
                if prepare_for_training:
                    # Convert to binary format
                    binary_data = self.convert_image_to_binary(img_path)

                    if binary_data:
                        # Save as .bin file
                        output_path = output_family_dir / f"{img_path.stem}.bin"
                        with open(output_path, 'wb') as f:
                            f.write(binary_data)

                        self.stats["processed"] += 1
                    else:
                        self.stats["corrupted"].append(str(img_path))
                else:
                    # Just copy the image
                    output_path = output_family_dir / img_path.name
                    shutil.copy2(img_path, output_path)
                    self.stats["processed"] += 1

                self.stats["families"][canonical_name] += 1

            self.stats["total_samples"] += len(images)

        logger.info(f"\nProcessing complete:")
        logger.info(f"  Total samples: {self.stats['total_samples']}")
        logger.info(f"  Families: {len(self.stats['families'])}")
        logger.info(f"  Processed: {self.stats['processed']}")
        logger.info(f"  Corrupted: {len(self.stats['corrupted'])}")

        # Save metadata
        metadata = {
            "dataset": "Malimg",
            "version": "1.0",
            "source": "Vision Research Lab, UC Santa Barbara",
            "total_samples": self.stats["total_samples"],
            "num_families": len(self.stats["families"]),
            "families": dict(self.stats["families"]),
            "prepared_for_training": prepare_for_training,
        }

        metadata_path = self.output_dir / "malimg_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"\nMetadata saved to {metadata_path}")

        return self.stats

    def create_splits(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42
    ) -> None:
        """
        Create train/val/test splits with stratification by family.

        Args:
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            seed: Random seed for reproducibility
        """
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

            # Copy files to splits
            for i, sample in enumerate(samples):
                if i < train_end:
                    dest = train_dir / family_name / sample.name
                elif i < val_end:
                    dest = val_dir / family_name / sample.name
                else:
                    dest = test_dir / family_name / sample.name

                shutil.copy2(sample, dest)

        # Count samples in each split
        train_count = sum(1 for _ in train_dir.rglob("*") if _.is_file())
        val_count = sum(1 for _ in val_dir.rglob("*") if _.is_file())
        test_count = sum(1 for _ in test_dir.rglob("*") if _.is_file())

        logger.info(f"Splits created:")
        logger.info(f"  Train: {train_count} samples ({train_count/self.stats['total_samples']*100:.1f}%)")
        logger.info(f"  Val:   {val_count} samples ({val_count/self.stats['total_samples']*100:.1f}%)")
        logger.info(f"  Test:  {test_count} samples ({test_count/self.stats['total_samples']*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare Malimg malware image dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download from Kaggle
    python download_malimg.py --output data/malimg --kaggle

    # Extract manual download
    python download_malimg.py --input ~/Downloads/malimg.zip --output data/malimg --extract-only

    # Prepare for training
    python download_malimg.py --output data/malimg --prepare-for-training --create-splits

Notes:
    - Requires Kaggle API credentials (~/.kaggle/kaggle.json)
    - Or download manually from https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset
    - Dataset size: ~450MB compressed, ~1.2GB extracted
        """
    )

    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for dataset")
    parser.add_argument("--kaggle", action="store_true",
                        help="Download from Kaggle (requires credentials)")
    parser.add_argument("--kaggle-credentials", type=str,
                        help="Path to kaggle.json credentials file")
    parser.add_argument("--input", "-i", type=str,
                        help="Path to manually downloaded ZIP file")
    parser.add_argument("--extract-only", action="store_true",
                        help="Only extract ZIP, don't download")
    parser.add_argument("--prepare-for-training", action="store_true",
                        help="Convert images to binary format for training")
    parser.add_argument("--create-splits", action="store_true",
                        help="Create train/val/test splits")

    args = parser.parse_args()

    downloader = MalimgDownloader(args.output)

    # Download or extract
    if args.kaggle and not args.extract_only:
        success = downloader.download_from_kaggle(args.kaggle_credentials)
        if not success:
            sys.exit(1)
    elif args.input:
        success = downloader.extract_manual_download(args.input)
        if not success:
            sys.exit(1)
    elif not args.extract_only:
        logger.error("Must specify --kaggle or --input for data source")
        sys.exit(1)

    # Process dataset
    stats = downloader.process_dataset(prepare_for_training=args.prepare_for_training)

    if stats["total_samples"] == 0:
        logger.error("No samples found. Check that the dataset was extracted correctly.")
        sys.exit(1)

    # Create splits if requested
    if args.create_splits:
        downloader.create_splits()

    logger.info("\n" + "="*60)
    logger.info("Malimg dataset ready!")
    logger.info(f"Location: {downloader.output_dir}")
    logger.info(f"Samples: {stats['total_samples']}")
    logger.info(f"Families: {len(stats['families'])}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
