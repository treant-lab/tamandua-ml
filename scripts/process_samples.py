#!/usr/bin/env python3
"""
Sample Processing Pipeline for Malware-SMELL Training.

Processes raw binary samples into training-ready format:
1. Extracts PE/ELF features
2. Generates binary images
3. Creates label files with family/detection info
4. Splits into train/val/test sets

Usage:
    # Process samples from malware and goodware directories
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed

    # Process with custom image size
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed --image-size 128

    # Process with custom train/val/test split
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed \\
        --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15
"""

import argparse
import hashlib
import json
import logging
import os
import pickle
import random
import struct
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.preprocessing.binary_to_image import (
        binary_to_image,
        binary_to_grayscale_image,
        calculate_entropy,
        extract_pe_sections_image,
    )
except ImportError:
    # Minimal implementation if imports fail
    def binary_to_grayscale_image(data: bytes, size: int = 64) -> np.ndarray:
        byte_array = np.frombuffer(data, dtype=np.uint8)
        total = size * size
        if len(byte_array) < total:
            byte_array = np.pad(byte_array, (0, total - len(byte_array)), mode='constant')
        else:
            byte_array = byte_array[:total]
        return byte_array.reshape((size, size))

    def calculate_entropy(data: bytes) -> float:
        if len(data) == 0:
            return 0.0
        counts = np.zeros(256, dtype=np.int64)
        for b in data:
            counts[b] += 1
        probs = counts[counts > 0] / len(data)
        return -np.sum(probs * np.log2(probs))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SampleFeatures:
    """Extracted features from a binary sample."""
    sha256: str
    file_size: int = 0
    entropy: float = 0.0
    file_type: str = ""
    architecture: str = ""

    # PE-specific features
    is_pe: bool = False
    is_dll: bool = False
    is_driver: bool = False
    num_sections: int = 0
    section_names: List[str] = field(default_factory=list)
    section_entropies: List[float] = field(default_factory=list)
    import_count: int = 0
    export_count: int = 0
    has_resources: bool = False
    has_overlay: bool = False
    has_debug: bool = False

    # ELF-specific features
    is_elf: bool = False
    is_shared_object: bool = False
    elf_machine: str = ""

    # Image features
    image_mean: float = 0.0
    image_std: float = 0.0

    # Labels
    label: int = 0  # 0=goodware, 1=malware
    family: str = ""
    detection_rate: float = 0.0


@dataclass
class ProcessedSample:
    """A fully processed sample ready for training."""
    sha256: str
    image_path: str
    features: SampleFeatures
    split: str = ""  # train, val, test


def detect_pe(data: bytes) -> Dict[str, Any]:
    """Extract PE features from binary data."""
    features = {
        "is_pe": False,
        "is_dll": False,
        "is_driver": False,
        "num_sections": 0,
        "section_names": [],
        "section_entropies": [],
        "import_count": 0,
        "export_count": 0,
        "has_resources": False,
        "has_overlay": False,
        "has_debug": False,
        "architecture": "unknown",
    }

    if len(data) < 64 or data[:2] != b'MZ':
        return features

    try:
        import pefile
        pe = pefile.PE(data=data, fast_load=True)

        features["is_pe"] = True
        features["is_dll"] = pe.is_dll()
        features["is_driver"] = pe.is_driver()

        # Architecture
        machine = pe.FILE_HEADER.Machine
        if machine == 0x8664:
            features["architecture"] = "x64"
        elif machine == 0x014c:
            features["architecture"] = "x86"
        elif machine == 0xAA64:
            features["architecture"] = "arm64"

        # Sections
        features["num_sections"] = len(pe.sections)
        for section in pe.sections:
            name = section.Name.decode('utf-8', errors='ignore').rstrip('\x00')
            features["section_names"].append(name)
            section_data = section.get_data()
            features["section_entropies"].append(calculate_entropy(section_data))

        # Load directories for additional info
        pe.parse_data_directories()

        # Imports
        if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                features["import_count"] += len(entry.imports)

        # Exports
        if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT'):
            features["export_count"] = len(pe.DIRECTORY_ENTRY_EXPORT.symbols)

        # Resources
        features["has_resources"] = hasattr(pe, 'DIRECTORY_ENTRY_RESOURCE')

        # Debug
        features["has_debug"] = hasattr(pe, 'DIRECTORY_ENTRY_DEBUG')

        # Overlay
        overlay_offset = pe.get_overlay_data_start_offset()
        features["has_overlay"] = overlay_offset is not None and overlay_offset < len(data)

        pe.close()

    except ImportError:
        # pefile not available, do basic parsing
        try:
            pe_offset = struct.unpack_from('<I', data, 0x3C)[0]
            if data[pe_offset:pe_offset+4] == b'PE\x00\x00':
                features["is_pe"] = True
                machine = struct.unpack_from('<H', data, pe_offset + 4)[0]
                if machine == 0x8664:
                    features["architecture"] = "x64"
                elif machine == 0x014c:
                    features["architecture"] = "x86"

                characteristics = struct.unpack_from('<H', data, pe_offset + 22)[0]
                features["is_dll"] = bool(characteristics & 0x2000)

                num_sections = struct.unpack_from('<H', data, pe_offset + 6)[0]
                features["num_sections"] = num_sections
        except:
            pass

    except Exception as e:
        logger.debug(f"PE parsing error: {e}")

    return features


def detect_elf(data: bytes) -> Dict[str, Any]:
    """Extract ELF features from binary data."""
    features = {
        "is_elf": False,
        "is_shared_object": False,
        "elf_machine": "",
        "architecture": "unknown",
    }

    if len(data) < 64 or data[:4] != b'\x7fELF':
        return features

    features["is_elf"] = True

    # Class (32/64 bit)
    ei_class = data[4]
    if ei_class == 1:
        features["architecture"] = "x86"
    elif ei_class == 2:
        features["architecture"] = "x64"

    # Type
    e_type = struct.unpack_from('<H', data, 16)[0]
    if e_type == 3:  # ET_DYN
        features["is_shared_object"] = True

    # Machine
    e_machine = struct.unpack_from('<H', data, 18)[0]
    machines = {3: "x86", 62: "x86_64", 183: "aarch64", 40: "arm"}
    features["elf_machine"] = machines.get(e_machine, f"unknown_{e_machine}")

    return features


def extract_features(file_path: str, label: int = 0, family: str = "") -> Optional[SampleFeatures]:
    """
    Extract features from a binary file.

    Args:
        file_path: Path to binary file
        label: 0 for goodware, 1 for malware
        family: Malware family name

    Returns:
        SampleFeatures or None if extraction fails
    """
    try:
        with open(file_path, 'rb') as f:
            data = f.read()

        sha256 = hashlib.sha256(data).hexdigest().lower()

        features = SampleFeatures(
            sha256=sha256,
            file_size=len(data),
            entropy=calculate_entropy(data),
            label=label,
            family=family,
        )

        # Detect file type
        if data[:2] == b'MZ':
            pe_features = detect_pe(data)
            features.is_pe = pe_features["is_pe"]
            features.is_dll = pe_features["is_dll"]
            features.is_driver = pe_features["is_driver"]
            features.num_sections = pe_features["num_sections"]
            features.section_names = pe_features["section_names"]
            features.section_entropies = pe_features["section_entropies"]
            features.import_count = pe_features["import_count"]
            features.export_count = pe_features["export_count"]
            features.has_resources = pe_features["has_resources"]
            features.has_overlay = pe_features["has_overlay"]
            features.has_debug = pe_features["has_debug"]
            features.architecture = pe_features["architecture"]
            features.file_type = "pe"

        elif data[:4] == b'\x7fELF':
            elf_features = detect_elf(data)
            features.is_elf = elf_features["is_elf"]
            features.is_shared_object = elf_features["is_shared_object"]
            features.elf_machine = elf_features["elf_machine"]
            features.architecture = elf_features["architecture"]
            features.file_type = "elf"

        elif data[:4] in (b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf',
                          b'\xce\xfa\xed\xfe', b'\xcf\xfa\xed\xfe'):
            features.file_type = "macho"

        else:
            features.file_type = "unknown"

        return features

    except Exception as e:
        logger.error(f"Feature extraction failed for {file_path}: {e}")
        return None


def process_sample(
    file_path: str,
    output_dir: str,
    label: int,
    family: str,
    image_size: int = 64,
) -> Optional[ProcessedSample]:
    """
    Process a single sample.

    Args:
        file_path: Path to binary file
        output_dir: Output directory for images
        label: 0 for goodware, 1 for malware
        family: Malware family name
        image_size: Size of output image

    Returns:
        ProcessedSample or None if processing fails
    """
    try:
        # Extract features
        features = extract_features(file_path, label, family)
        if features is None:
            return None

        # Read binary data
        with open(file_path, 'rb') as f:
            data = f.read()

        # Generate image
        image = binary_to_grayscale_image(data, size=image_size)
        features.image_mean = float(np.mean(image))
        features.image_std = float(np.std(image))

        # Save image
        image_dir = Path(output_dir) / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        image_path = image_dir / f"{features.sha256}.npy"
        np.save(str(image_path), image)

        return ProcessedSample(
            sha256=features.sha256,
            image_path=str(image_path),
            features=features,
        )

    except Exception as e:
        logger.error(f"Processing failed for {file_path}: {e}")
        return None


class SampleProcessor:
    """
    Processes binary samples into training-ready format.

    Features:
    - Parallel processing
    - Feature extraction
    - Image generation
    - Train/val/test splitting
    - Metadata management
    """

    def __init__(
        self,
        output_dir: str,
        image_size: int = 64,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        max_workers: int = 4,
        random_seed: int = 42,
    ):
        """
        Initialize the processor.

        Args:
            output_dir: Output directory for processed data
            image_size: Size of generated images
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            max_workers: Number of parallel workers
            random_seed: Random seed for reproducibility
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.image_size = image_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.max_workers = max_workers
        self.random_seed = random_seed

        random.seed(random_seed)
        np.random.seed(random_seed)

        # Create subdirectories
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "features").mkdir(exist_ok=True)

        # Track processed samples
        self.processed: List[ProcessedSample] = []

        # Statistics
        self.stats = {
            "total_files": 0,
            "processed": 0,
            "failed": 0,
            "malware": 0,
            "goodware": 0,
            "train": 0,
            "val": 0,
            "test": 0,
        }

    def _load_metadata_file(self, metadata_dir: Path) -> Dict[str, Dict]:
        """Load metadata from JSON files in a directory."""
        metadata = {}

        if not metadata_dir.exists():
            return metadata

        for json_file in metadata_dir.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    sha256 = data.get("sha256", json_file.stem)
                    metadata[sha256.lower()] = data
            except Exception as e:
                logger.debug(f"Failed to load metadata from {json_file}: {e}")

        return metadata

    def _get_family_from_metadata(self, sha256: str, metadata: Dict[str, Dict]) -> str:
        """Extract family name from metadata."""
        info = metadata.get(sha256.lower(), {})

        # Try various fields
        family = info.get("vx_family", "")
        if not family:
            family = info.get("suggested_family", "")
        if not family:
            family = info.get("signature", "")
        if not family:
            family = info.get("family", "")

        return family or "unknown"

    def process_directory(
        self,
        directory: str,
        label: int,
        metadata_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> List[ProcessedSample]:
        """
        Process all samples in a directory.

        Args:
            directory: Directory containing samples
            label: 0 for goodware, 1 for malware
            metadata_dir: Directory containing metadata JSON files
            max_samples: Maximum samples to process

        Returns:
            List of processed samples
        """
        dir_path = Path(directory)

        if not dir_path.exists():
            logger.error(f"Directory not found: {directory}")
            return []

        # Load metadata
        metadata = {}
        if metadata_dir:
            metadata = self._load_metadata_file(Path(metadata_dir))
        else:
            # Try default metadata subdirectory
            metadata = self._load_metadata_file(dir_path / "metadata")

        # Get all binary files
        files = []
        for ext in ['*.bin', '*.exe', '*.dll', '*.so', '*.dylib', '*']:
            files.extend(dir_path.glob(ext))

        # Filter to actual files and deduplicate
        files = list(set(f for f in files if f.is_file()))

        if max_samples:
            files = files[:max_samples]

        self.stats["total_files"] += len(files)
        logger.info(f"Processing {len(files)} files from {directory}...")

        processed_samples = []

        # Process in parallel
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}

            for file_path in files:
                sha256 = file_path.stem.lower()
                family = self._get_family_from_metadata(sha256, metadata)

                future = executor.submit(
                    process_sample,
                    str(file_path),
                    str(self.output_dir),
                    label,
                    family,
                    self.image_size,
                )
                futures[future] = file_path

            for i, future in enumerate(as_completed(futures)):
                file_path = futures[future]

                try:
                    result = future.result()

                    if result:
                        processed_samples.append(result)
                        self.stats["processed"] += 1

                        if label == 1:
                            self.stats["malware"] += 1
                        else:
                            self.stats["goodware"] += 1
                    else:
                        self.stats["failed"] += 1

                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
                    self.stats["failed"] += 1

                if (i + 1) % 500 == 0:
                    logger.info(f"Progress: {i + 1}/{len(files)} "
                               f"(processed: {self.stats['processed']}, "
                               f"failed: {self.stats['failed']})")

        return processed_samples

    def split_dataset(self) -> None:
        """Split processed samples into train/val/test sets."""
        if not self.processed:
            logger.warning("No samples to split")
            return

        # Shuffle samples
        random.shuffle(self.processed)

        total = len(self.processed)
        train_end = int(total * self.train_ratio)
        val_end = train_end + int(total * self.val_ratio)

        # Assign splits
        for i, sample in enumerate(self.processed):
            if i < train_end:
                sample.split = "train"
                self.stats["train"] += 1
            elif i < val_end:
                sample.split = "val"
                self.stats["val"] += 1
            else:
                sample.split = "test"
                self.stats["test"] += 1

        logger.info(f"Split: {self.stats['train']} train, "
                   f"{self.stats['val']} val, {self.stats['test']} test")

    def save_dataset(self) -> None:
        """Save processed dataset to disk."""
        # Save samples by split
        for split in ["train", "val", "test"]:
            split_samples = [s for s in self.processed if s.split == split]

            if not split_samples:
                continue

            split_dir = self.output_dir / split
            split_dir.mkdir(exist_ok=True)

            # Create label mapping
            labels_file = split_dir / "labels.json"
            labels = {}

            for sample in split_samples:
                labels[sample.sha256] = {
                    "label": sample.features.label,
                    "family": sample.features.family,
                    "image_path": sample.image_path,
                }

            with open(labels_file, 'w') as f:
                json.dump(labels, f, indent=2)

            logger.info(f"Saved {len(split_samples)} samples to {split_dir}")

        # Save full feature dataset
        features_file = self.output_dir / "features" / "all_features.pkl"
        features_data = {
            s.sha256: asdict(s.features)
            for s in self.processed
        }

        with open(features_file, 'wb') as f:
            pickle.dump(features_data, f)

        logger.info(f"Saved features to {features_file}")

        # Save manifest
        manifest = {
            "created": datetime.now().isoformat(),
            "image_size": self.image_size,
            "total_samples": len(self.processed),
            "malware_samples": self.stats["malware"],
            "goodware_samples": self.stats["goodware"],
            "train_samples": self.stats["train"],
            "val_samples": self.stats["val"],
            "test_samples": self.stats["test"],
            "splits": {
                "train_ratio": self.train_ratio,
                "val_ratio": self.val_ratio,
                "test_ratio": self.test_ratio,
            },
            "random_seed": self.random_seed,
        }

        manifest_file = self.output_dir / "manifest.json"
        with open(manifest_file, 'w') as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Saved manifest to {manifest_file}")

        # Save family distribution
        families = {}
        for sample in self.processed:
            family = sample.features.family or "unknown"
            families[family] = families.get(family, 0) + 1

        families_file = self.output_dir / "family_distribution.json"
        with open(families_file, 'w') as f:
            json.dump(dict(sorted(families.items(), key=lambda x: x[1], reverse=True)), f, indent=2)

        logger.info(f"Saved family distribution to {families_file}")

    def process(
        self,
        malware_dir: str,
        goodware_dir: str,
        malware_metadata_dir: Optional[str] = None,
        goodware_metadata_dir: Optional[str] = None,
        max_malware: Optional[int] = None,
        max_goodware: Optional[int] = None,
    ) -> None:
        """
        Run the full processing pipeline.

        Args:
            malware_dir: Directory containing malware samples
            goodware_dir: Directory containing goodware samples
            malware_metadata_dir: Optional metadata directory for malware
            goodware_metadata_dir: Optional metadata directory for goodware
            max_malware: Maximum malware samples to process
            max_goodware: Maximum goodware samples to process
        """
        # Process malware
        logger.info("Processing malware samples...")
        malware_samples = self.process_directory(
            malware_dir, label=1, metadata_dir=malware_metadata_dir, max_samples=max_malware
        )
        self.processed.extend(malware_samples)

        # Process goodware
        logger.info("Processing goodware samples...")
        goodware_samples = self.process_directory(
            goodware_dir, label=0, metadata_dir=goodware_metadata_dir, max_samples=max_goodware
        )
        self.processed.extend(goodware_samples)

        # Split and save
        self.split_dataset()
        self.save_dataset()

    def print_stats(self) -> None:
        """Print processing statistics."""
        print("\n" + "=" * 50)
        print("Sample Processing Statistics")
        print("=" * 50)
        print(f"Total files:     {self.stats['total_files']}")
        print(f"Processed:       {self.stats['processed']}")
        print(f"Failed:          {self.stats['failed']}")
        print(f"Malware:         {self.stats['malware']}")
        print(f"Goodware:        {self.stats['goodware']}")
        print(f"Train set:       {self.stats['train']}")
        print(f"Validation set:  {self.stats['val']}")
        print(f"Test set:        {self.stats['test']}")
        print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Process binary samples for ML training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic processing
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed

    # Custom image size
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed --image-size 128

    # Custom split ratios
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed \\
        --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15

    # Limit samples
    python process_samples.py --malware data/malware --goodware data/goodware --output data/processed \\
        --max-malware 10000 --max-goodware 5000
        """
    )

    parser.add_argument("--malware", "-m", type=str, required=True,
                        help="Directory containing malware samples")
    parser.add_argument("--goodware", "-g", type=str, required=True,
                        help="Directory containing goodware samples")
    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for processed data")
    parser.add_argument("--image-size", type=int, default=64,
                        help="Size of generated images")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="Proportion for training set")
    parser.add_argument("--val-ratio", type=float, default=0.1,
                        help="Proportion for validation set")
    parser.add_argument("--test-ratio", type=float, default=0.1,
                        help="Proportion for test set")
    parser.add_argument("--max-malware", type=int,
                        help="Maximum malware samples to process")
    parser.add_argument("--max-goodware", type=int,
                        help="Maximum goodware samples to process")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel workers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--malware-metadata", type=str,
                        help="Directory containing malware metadata JSON files")
    parser.add_argument("--goodware-metadata", type=str,
                        help="Directory containing goodware metadata JSON files")

    args = parser.parse_args()

    # Validate ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        logger.error(f"Split ratios must sum to 1.0, got {total_ratio}")
        sys.exit(1)

    processor = SampleProcessor(
        output_dir=args.output,
        image_size=args.image_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_workers=args.workers,
        random_seed=args.seed,
    )

    processor.process(
        malware_dir=args.malware,
        goodware_dir=args.goodware,
        malware_metadata_dir=args.malware_metadata,
        goodware_metadata_dir=args.goodware_metadata,
        max_malware=args.max_malware,
        max_goodware=args.max_goodware,
    )

    processor.print_stats()


if __name__ == "__main__":
    main()
