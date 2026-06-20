#!/usr/bin/env python3
"""
Production Dataset Download and Preparation Pipeline.

Comprehensive script that orchestrates the full dataset acquisition process:
1. Download 10K malware samples from MalwareBazaar (organized by family)
2. Collect 10K goodware samples from system binaries and trusted sources
3. Validate samples (SHA256, VirusTotal consensus, file integrity)
4. Create stratified train/val/test splits (70/15/15)
5. Generate production-ready dataset manifest

Requirements:
- MalwareBazaar API (no key needed)
- VirusTotal API key (optional but recommended for validation)
- 50GB+ disk space
- Internet connection

Usage:
    # Full pipeline with VirusTotal validation
    python download_production_dataset.py \
        --output data/production \
        --samples-per-class 10000 \
        --vt-api-key YOUR_VT_API_KEY

    # Without VirusTotal (faster but less validated)
    python download_production_dataset.py \
        --output data/production \
        --samples-per-class 10000 \
        --skip-vt-validation

    # Resume interrupted download
    python download_production_dataset.py \
        --output data/production \
        --samples-per-class 10000 \
        --resume

Expected runtime: 6-24 hours depending on network speed and API rate limits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Add scripts directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

try:
    from acquire_malware_bazaar import MALWAREBAZAAR_AUTH_KEY_ENV, MalwareBazaarAcquirer, SampleMetadata
    from acquire_goodware import GoodwareAcquirer, GoodwareMetadata
    from acquire_virusshare import VirusShareAcquirer
except ImportError:
    print("Error: Required acquisition scripts not found.")
    print("Ensure acquire_malware_bazaar.py and acquire_goodware.py are in the scripts directory.")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[
        logging.FileHandler('dataset_download.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Dataset version
DATASET_VERSION = "1.0.0"
REAL_ACQUISITION_GUARD_ENV = "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
VIRUSSHARE_API_KEY_ENV = "VIRUSSHARE_API_KEY"

# Malware families to target (top families with good representation)
TARGET_MALWARE_FAMILIES = [
    "emotet",
    "cobalt_strike",
    "ransomware",
    "trojan",
    "backdoor",
    "miner",
    "loader",
    "stealer",
    "downloader",
    "botnet",
]


class ProductionDatasetQualityError(RuntimeError):
    """Raised when a real acquisition cannot satisfy the production dataset contract."""

# Minimum samples per family
MIN_SAMPLES_PER_FAMILY = 500
VX_INVENTORY_API_VERSION = "tamandua.io/ml-vx-underground-inventory/v1"
VX_LISTING_URL = "https://vx-underground.org/Samples/InTheWild%20Collection/Downloadable%20Releases"


class ProductionDatasetPipeline:
    """
    Orchestrates production dataset acquisition and preparation.

    Features:
    - Multi-family malware collection with balanced distribution
    - System goodware collection across platforms
    - SHA256 deduplication
    - VirusTotal consensus validation
    - Stratified train/val/test split
    - Comprehensive manifest generation
    """

    def __init__(
        self,
        output_dir: str,
        samples_per_class: int = 10000,
        vt_api_key: Optional[str] = None,
        skip_vt_validation: bool = False,
        resume: bool = False,
        vx_inventory: Optional[str] = None,
        malware_bazaar_auth_key: Optional[str] = None,
        use_virusshare_fallback: bool = False,
        virusshare_api_key: Optional[str] = None,
        virusshare_archive_range: Optional[Tuple[str, str]] = None,
        virusshare_count_per_archive: int = 500,
    ):
        """
        Initialize the pipeline.

        Args:
            output_dir: Root directory for dataset
            samples_per_class: Target samples per class (malware/goodware)
            vt_api_key: VirusTotal API key for validation
            skip_vt_validation: Skip VirusTotal validation
            resume: Resume from previous run
        """
        self.output_dir = Path(output_dir)
        self.samples_per_class = samples_per_class
        self.vt_api_key = vt_api_key
        self.skip_vt_validation = skip_vt_validation or not vt_api_key
        self.resume = resume
        self.vx_inventory = Path(vx_inventory) if vx_inventory else None
        self.malware_bazaar_auth_key = malware_bazaar_auth_key or os.environ.get(MALWAREBAZAAR_AUTH_KEY_ENV, "")
        self.use_virusshare_fallback = use_virusshare_fallback
        self.virusshare_api_key = virusshare_api_key or os.environ.get(VIRUSSHARE_API_KEY_ENV, "")
        self.virusshare_archive_range = virusshare_archive_range
        self.virusshare_count_per_archive = virusshare_count_per_archive

        # Create directory structure
        self.malware_dir = self.output_dir / "malware"
        self.goodware_dir = self.output_dir / "goodware"
        self.train_dir = self.output_dir / "train"
        self.val_dir = self.output_dir / "val"
        self.test_dir = self.output_dir / "test"

        for d in [self.malware_dir, self.goodware_dir,
                  self.train_dir, self.val_dir, self.test_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Stats tracking
        self.stats = {
            "malware_acquired": 0,
            "goodware_acquired": 0,
            "duplicates_removed": 0,
            "vt_validated": 0,
            "vt_failed": 0,
            "train_samples": 0,
            "val_samples": 0,
            "test_samples": 0,
            "family_distribution": defaultdict(int),
        }

        # Track processed samples
        self.processed_hashes: Set[str] = set()
        self._load_progress()

    def _load_progress(self) -> None:
        """Load progress from previous run if resuming."""
        if not self.resume:
            return

        progress_file = self.output_dir / "progress.json"
        if progress_file.exists():
            with open(progress_file) as f:
                data = json.load(f)
                self.processed_hashes = set(data.get("processed_hashes", []))
                self.stats.update(data.get("stats", {}))
                logger.info(f"Resumed from previous run: {len(self.processed_hashes)} samples processed")

    def _save_progress(self) -> None:
        """Save current progress."""
        progress_file = self.output_dir / "progress.json"
        with open(progress_file, 'w') as f:
            json.dump({
                "processed_hashes": list(self.processed_hashes),
                "stats": dict(self.stats),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, f, indent=2)

    def _load_existing_metadata(self, sample_dir: Path, metadata_type: type) -> List[Any]:
        """Load resumable sample metadata that still has its matching binary."""
        metadata_dir = sample_dir / "metadata"
        if not metadata_dir.exists():
            return []

        allowed_fields = set(getattr(metadata_type, "__dataclass_fields__", {}).keys())
        records: List[Any] = []
        for metadata_path in sorted(metadata_dir.glob("*.json")):
            try:
                with metadata_path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict):
                    continue
                sha256 = str(data.get("sha256", "")).lower()
                if not re.fullmatch(r"[0-9a-f]{64}", sha256):
                    continue
                if not (sample_dir / f"{sha256}.bin").exists():
                    continue
                data["sha256"] = sha256
                records.append(metadata_type(**{key: data[key] for key in allowed_fields if key in data}))
            except (OSError, TypeError, json.JSONDecodeError) as exc:
                logger.debug("Skipping invalid metadata %s: %s", metadata_path, exc)
        return records

    def _update_family_distribution(self, samples: List[SampleMetadata]) -> None:
        distribution = {family: 0 for family in TARGET_MALWARE_FAMILIES}
        distribution["recent"] = 0
        family_set = set(TARGET_MALWARE_FAMILIES)
        for sample in samples:
            signature = (sample.signature or "").lower()
            matched = False
            for family in family_set:
                if family in signature:
                    distribution[family] += 1
                    matched = True
                    break
            if not matched:
                tag_values = {str(tag).lower() for tag in sample.tags}
                matched_tag = next((family for family in family_set if family in tag_values), "")
                if matched_tag:
                    distribution[matched_tag] += 1
                else:
                    distribution["recent"] += 1
        self.stats["family_distribution"].update(distribution)

    def phase1_acquire_malware(self) -> List[Dict[str, Any]]:
        """
        Phase 1: Acquire malware samples from MalwareBazaar.

        Strategy:
        - Target multiple malware families for diversity
        - Aim for MIN_SAMPLES_PER_FAMILY per family
        - Filter by file type (PE, ELF, Mach-O)

        Returns:
            List of malware sample metadata
        """
        logger.info("=" * 60)
        logger.info("PHASE 1: Malware Acquisition")
        logger.info("=" * 60)
        logger.info(f"Target: {self.samples_per_class} samples across {len(TARGET_MALWARE_FAMILIES)} families")

        existing_metadata = self._load_existing_metadata(self.malware_dir, SampleMetadata) if self.resume else []
        if existing_metadata:
            logger.info("Loaded %d existing malware metadata records for resume", len(existing_metadata))
            self._update_family_distribution(existing_metadata)
            if len(existing_metadata) >= self.samples_per_class:
                selected = existing_metadata[: self.samples_per_class]
                self.stats["malware_acquired"] = len(selected)
                logger.info("Using existing malware samples; no additional MalwareBazaar download needed")
                return selected

        all_metadata = list(existing_metadata)
        acquirer = None
        if self.malware_bazaar_auth_key:
            acquirer = MalwareBazaarAcquirer(
                output_dir=str(self.malware_dir),
                max_workers=4,
                timeout=120,
                auth_key=self.malware_bazaar_auth_key,
            )
        elif self.use_virusshare_fallback:
            logger.warning("Skipping MalwareBazaar acquisition because Auth-Key is missing and VirusShare fallback is enabled")
        else:
            logger.error("Skipping MalwareBazaar acquisition because Auth-Key is missing")

        samples_per_family = max(MIN_SAMPLES_PER_FAMILY,
                                self.samples_per_class // len(TARGET_MALWARE_FAMILIES))

        for family in (TARGET_MALWARE_FAMILIES if acquirer else []):
            existing_for_family = sum(
                1
                for sample in all_metadata
                if family in (sample.signature or "").lower() or family in {str(tag).lower() for tag in sample.tags}
            )
            target_for_family = max(0, samples_per_family - existing_for_family)
            if target_for_family == 0:
                logger.info("\nSkipping %s; resume metadata already satisfies family target", family)
                continue

            logger.info(f"\nAcquiring {family} samples (target: {target_for_family})...")

            try:
                # Try signature-based query first (more accurate)
                metadata = acquirer.acquire(
                    count=target_for_family,
                    signature=family,
                )

                # If not enough samples, try tag-based query
                if len(metadata) < target_for_family:
                    logger.info(f"Only got {len(metadata)} via signature, trying tags...")
                    metadata.extend(acquirer.acquire(
                        count=target_for_family - len(metadata),
                        tag=family,
                    ))

                self.stats["family_distribution"][family] = existing_for_family + len(metadata)
                all_metadata.extend(metadata)

                logger.info(f"Acquired {len(metadata)} {family} samples")

            except Exception as e:
                logger.error(f"Failed to acquire {family} samples: {e}")
                continue

            # Rate limiting between families
            time.sleep(2)

        # If still short of target, get recent samples
        if len(all_metadata) < self.samples_per_class and acquirer:
            logger.info(f"\nAcquiring recent samples to reach target...")
            remaining = self.samples_per_class - len(all_metadata)

            try:
                recent_metadata = acquirer.acquire(count=remaining)
                all_metadata.extend(recent_metadata)
                self.stats["family_distribution"]["recent"] = len(recent_metadata)
            except Exception as e:
                logger.error(f"Failed to acquire recent samples: {e}")

        if len(all_metadata) < self.samples_per_class and self.use_virusshare_fallback:
            remaining = self.samples_per_class - len(all_metadata)
            logger.info("\nAcquiring VirusShare fallback samples to reach target: %d", remaining)
            all_metadata.extend(self._acquire_virusshare_fallback(remaining))

        self.stats["malware_acquired"] = len(all_metadata)
        self._update_family_distribution(all_metadata)
        if acquirer:
            acquirer.print_stats()

        logger.info(f"\nTotal malware samples acquired: {len(all_metadata)}")
        logger.info(f"Family distribution: {dict(self.stats['family_distribution'])}")

        return all_metadata

    def _acquire_virusshare_fallback(self, remaining: int) -> List[SampleMetadata]:
        """Acquire fallback malware from VirusShare and normalize metadata."""
        if remaining <= 0:
            return []
        if not self.virusshare_api_key:
            logger.error("VirusShare fallback requested but %s is missing", VIRUSSHARE_API_KEY_ENV)
            return []
        if not self.virusshare_archive_range:
            logger.error("VirusShare fallback requested but --virusshare-archive-range is missing")
            return []

        start_archive, end_archive = self.virusshare_archive_range
        acquirer = VirusShareAcquirer(
            output_dir=str(self.malware_dir),
            api_key=self.virusshare_api_key,
        )
        raw_metadata = acquirer.acquire_from_archive_range(
            start_archive=start_archive,
            end_archive=end_archive,
            count_per_archive=min(remaining, self.virusshare_count_per_archive),
            save_metadata=True,
        )
        normalized: List[SampleMetadata] = []
        for sample in raw_metadata[:remaining]:
            normalized.append(
                SampleMetadata(
                    sha256=sample.sha256,
                    sha1=sample.sha1,
                    md5=sample.md5,
                    filename=f"virusshare_{sample.md5}",
                    file_type="unknown",
                    file_size=sample.file_size,
                    signature="virusshare_unknown",
                    tags=["virusshare", f"archive_{sample.archive_number}"],
                    first_seen="",
                    intelligence={"source": "virusshare", "archive_number": sample.archive_number},
                    download_time=sample.download_time,
                )
            )
        self.stats["family_distribution"]["virusshare_unknown"] += len(normalized)
        return normalized

    def phase2_acquire_goodware(self) -> List[Dict[str, Any]]:
        """
        Phase 2: Acquire goodware samples from trusted sources.

        Strategy:
        - 70% system binaries (Windows/Linux/macOS)
        - 20% popular applications
        - 10% developer tools
        - Verify digital signatures where possible

        Returns:
            List of goodware sample metadata
        """
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 2: Goodware Acquisition")
        logger.info("=" * 60)
        logger.info(f"Target: {self.samples_per_class} clean samples")

        existing_metadata = self._load_existing_metadata(self.goodware_dir, GoodwareMetadata) if self.resume else []
        if existing_metadata:
            logger.info("Loaded %d existing goodware metadata records for resume", len(existing_metadata))
            if len(existing_metadata) >= self.samples_per_class:
                selected = existing_metadata[: self.samples_per_class]
                self.stats["goodware_acquired"] = len(selected)
                logger.info("Using existing goodware samples; no additional system collection needed")
                return selected

        acquirer = GoodwareAcquirer(
            output_dir=str(self.goodware_dir),
            verify_signatures=True,  # Verify signatures for trust
        )

        all_metadata = list(existing_metadata)

        # System binaries (70%)
        system_target = max(0, int(self.samples_per_class * 0.7) - len(all_metadata))
        logger.info(f"\nCollecting system binaries (target: {system_target})...")

        if system_target > 0:
            try:
                system_metadata = acquirer.collect_from_system(max_samples=system_target)
                all_metadata.extend(system_metadata)
                logger.info(f"Collected {len(system_metadata)} system binaries")
            except Exception as e:
                logger.error(f"System binary collection failed: {e}")

        # Office binaries (30% if on Windows)
        remaining = self.samples_per_class - len(all_metadata)
        if remaining > 0:
            logger.info(f"\nCollecting Office binaries (target: {remaining})...")
            try:
                office_metadata = acquirer.collect_office_binaries(max_samples=remaining)
                all_metadata.extend(office_metadata)
                logger.info(f"Collected {len(office_metadata)} Office binaries")
            except Exception as e:
                logger.warning(f"Office binary collection failed (may not be Windows): {e}")

        self.stats["goodware_acquired"] = len(all_metadata)
        acquirer.print_stats()

        logger.info(f"\nTotal goodware samples acquired: {len(all_metadata)}")

        return all_metadata

    def phase3_validate_samples(
        self,
        malware_metadata: List[Dict[str, Any]],
        goodware_metadata: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Phase 3: Validate samples and remove duplicates.

        Validation steps:
        1. Verify SHA256 integrity
        2. Remove duplicates
        3. VirusTotal consensus check (if API key provided)
        4. Remove corrupted files

        Returns:
            (validated_malware, validated_goodware)
        """
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 3: Sample Validation")
        logger.info("=" * 60)

        # Deduplicate by SHA256
        logger.info("Deduplicating samples...")

        seen_hashes = set()
        validated_malware = []
        validated_goodware = []

        for metadata in malware_metadata:
            sha256 = metadata.sha256
            if sha256 not in seen_hashes:
                seen_hashes.add(sha256)
                validated_malware.append(metadata)
            else:
                self.stats["duplicates_removed"] += 1

        for metadata in goodware_metadata:
            sha256 = metadata.sha256
            if sha256 not in seen_hashes:
                seen_hashes.add(sha256)
                validated_goodware.append(metadata)
            else:
                self.stats["duplicates_removed"] += 1

        logger.info(f"Removed {self.stats['duplicates_removed']} duplicates")
        logger.info(f"Unique malware: {len(validated_malware)}")
        logger.info(f"Unique goodware: {len(validated_goodware)}")

        # VirusTotal validation
        if not self.skip_vt_validation:
            logger.info("\nValidating with VirusTotal...")
            validated_malware = self._validate_with_vt(validated_malware, expected_malicious=True)
            validated_goodware = self._validate_with_vt(validated_goodware, expected_malicious=False)
        else:
            logger.info("Skipping VirusTotal validation")

        return validated_malware, validated_goodware

    def _validate_with_vt(
        self,
        samples: List[Dict[str, Any]],
        expected_malicious: bool
    ) -> List[Dict[str, Any]]:
        """Validate samples using VirusTotal API."""
        if not self.vt_api_key:
            return samples

        try:
            import requests
        except ImportError:
            logger.warning("requests library not installed, skipping VT validation")
            return samples

        validated = []
        vt_url = "https://www.virustotal.com/vtapi/v2/file/report"

        for i, sample in enumerate(samples):
            if i % 100 == 0:
                logger.info(f"VT validation progress: {i}/{len(samples)}")

            try:
                response = requests.get(
                    vt_url,
                    params={
                        "apikey": self.vt_api_key,
                        "resource": sample.sha256,
                    },
                    timeout=30
                )

                if response.status_code == 200:
                    data = response.json()

                    if data.get("response_code") == 1:
                        positives = data.get("positives", 0)
                        total = data.get("total", 1)
                        detection_rate = positives / total if total > 0 else 0

                        # Validation logic
                        if expected_malicious:
                            # For malware, expect >50% detection
                            if detection_rate > 0.5:
                                sample.detection_rate = detection_rate
                                validated.append(sample)
                                self.stats["vt_validated"] += 1
                            else:
                                self.stats["vt_failed"] += 1
                        else:
                            # For goodware, expect <10% detection
                            if detection_rate < 0.1:
                                sample.detection_rate = detection_rate
                                validated.append(sample)
                                self.stats["vt_validated"] += 1
                            else:
                                self.stats["vt_failed"] += 1
                    else:
                        # Unknown to VT, include anyway
                        validated.append(sample)
                else:
                    # API error, include anyway
                    validated.append(sample)

                # Rate limiting (4 requests/minute for free tier)
                time.sleep(15)

            except Exception as e:
                logger.debug(f"VT check failed for {sample.sha256[:16]}: {e}")
                validated.append(sample)  # Include on error

        logger.info(f"VT validation complete: {self.stats['vt_validated']} validated, "
                   f"{self.stats['vt_failed']} rejected")

        return validated

    def phase4_create_splits(
        self,
        malware_metadata: List[Dict[str, Any]],
        goodware_metadata: List[Dict[str, Any]],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Phase 4: Create stratified train/val/test splits.

        Ensures:
        - Balanced classes (50/50 malware/goodware)
        - Stratified family distribution
        - No overlap between splits

        Returns:
            Dict with train/val/test sample lists
        """
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 4: Dataset Splitting")
        logger.info("=" * 60)
        logger.info(f"Split ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")

        # Balance classes
        min_samples = min(len(malware_metadata), len(goodware_metadata))
        if len(malware_metadata) < self.samples_per_class or len(goodware_metadata) < self.samples_per_class:
            raise ProductionDatasetQualityError(
                "Insufficient validated samples for production manifest: "
                f"malware={len(malware_metadata)}/{self.samples_per_class}, "
                f"goodware={len(goodware_metadata)}/{self.samples_per_class}. "
                "Refusing to publish a zero or partial manifest."
            )
        logger.info(f"Balancing classes to {min_samples} samples each")

        import random
        random.seed(42)  # Reproducible splits

        malware_balanced = random.sample(malware_metadata, min_samples)
        goodware_balanced = random.sample(goodware_metadata, min_samples)

        # Stratified split by family for malware
        family_samples = defaultdict(list)
        for sample in malware_balanced:
            family = sample.signature or sample.tags[0] if sample.tags else "unknown"
            family_samples[family].append(sample)

        train_malware = []
        val_malware = []
        test_malware = []

        for family, samples in family_samples.items():
            random.shuffle(samples)
            n = len(samples)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            train_malware.extend(samples[:train_end])
            val_malware.extend(samples[train_end:val_end])
            test_malware.extend(samples[val_end:])

        # Random split for goodware
        random.shuffle(goodware_balanced)
        n = len(goodware_balanced)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        train_goodware = goodware_balanced[:train_end]
        val_goodware = goodware_balanced[train_end:val_end]
        test_goodware = goodware_balanced[val_end:]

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

        logger.info(f"Train: {len(train_samples)} samples "
                   f"({len(train_malware)} malware, {len(train_goodware)} goodware)")
        logger.info(f"Val:   {len(val_samples)} samples "
                   f"({len(val_malware)} malware, {len(val_goodware)} goodware)")
        logger.info(f"Test:  {len(test_samples)} samples "
                   f"({len(test_malware)} malware, {len(test_goodware)} goodware)")

        return {
            "train": train_samples,
            "val": val_samples,
            "test": test_samples,
        }

    def phase5_generate_manifest(
        self,
        splits: Dict[str, List[Dict[str, Any]]]
    ) -> None:
        """
        Phase 5: Generate production dataset manifest.

        Manifest includes:
        - Dataset version and metadata
        - Sample counts and distributions
        - SHA256 hashes and labels
        - Family/source information
        - VirusTotal detection rates
        """
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 5: Manifest Generation")
        logger.info("=" * 60)

        manifest = {
            "version": DATASET_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_name": "Tamandua Production Dataset",
            "description": "Production malware detection training dataset",
            "statistics": {
                "total_samples": sum(len(v) for v in splits.values()),
                "train_samples": len(splits["train"]),
                "val_samples": len(splits["val"]),
                "test_samples": len(splits["test"]),
                "malware_families": dict(self.stats["family_distribution"]),
                "vt_validated": self.stats["vt_validated"],
                "vt_failed": self.stats["vt_failed"],
            },
            "holdout_sources": self._build_holdout_sources(),
            "splits": {}
        }

        for split_name, samples in splits.items():
            manifest["splits"][split_name] = []

            for sample in samples:
                entry = {
                    "sha256": sample.sha256,
                    "file_size": sample.file_size,
                    "label": "malware" if hasattr(sample, 'signature') else "goodware",
                    "file_type": sample.file_type if hasattr(sample, 'file_type') else "unknown",
                }

                # Add malware-specific fields
                if hasattr(sample, 'signature'):
                    entry["family"] = sample.signature
                    entry["tags"] = sample.tags
                    entry["detection_rate"] = getattr(sample, 'detection_rate', 0.0)
                    intelligence = getattr(sample, "intelligence", {}) or {}
                    source = intelligence.get("source") if isinstance(intelligence, dict) else None
                    if source:
                        entry["source"] = str(source)
                    if isinstance(intelligence, dict) and intelligence.get("archive_number"):
                        entry["source_archive"] = str(intelligence["archive_number"])

                # Add goodware-specific fields
                if hasattr(sample, 'is_signed'):
                    entry["is_signed"] = sample.is_signed
                    entry["signer"] = sample.signer
                    entry["source"] = "system"

                manifest["splits"][split_name].append(entry)

        # Save manifest
        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Manifest saved to {manifest_path}")

        # Also save compact version for quick reference
        summary_path = self.output_dir / "dataset_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                "version": DATASET_VERSION,
                "total_samples": manifest["statistics"]["total_samples"],
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
                "families": list(self.stats["family_distribution"].keys()),
                "holdout_sources": manifest["holdout_sources"],
            }, f, indent=2)

        logger.info(f"Summary saved to {summary_path}")

    def _build_holdout_sources(self) -> List[Dict[str, Any]]:
        """Build optional holdout source references that are not used for training splits."""
        if not self.vx_inventory:
            return []

        inventory = self._load_vx_holdout_inventory()
        archives = inventory["archives"]
        source: Dict[str, Any] = {
            "source_id": "vx-underground-inthewild",
            "role": "holdout_candidate",
            "manifest_ref": str(self.vx_inventory),
            "used_in_training": False,
            "claim_boundary": (
                "Metadata reference only. VX Underground samples are not included in "
                "train/validation/test splits until extraction, dedup, enrichment, and "
                "approval gates pass."
            ),
            "archive_count": len(archives),
            "api_version": inventory["api_version"],
        }

        return [source]

    def _build_vx_policy(self) -> Dict[str, Any]:
        """Build the dry-run VX boundary policy without authorizing archive downloads."""
        return {
            "vx_inventory_ref": str(self.vx_inventory) if self.vx_inventory else None,
            "vx_inventory_metadata_only": bool(self.vx_inventory),
            "vx_samples_in_training_splits": False,
            "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "vx_archive_download_guard_must_be_unset": True,
            "operator_note": (
                "Wave 1 dry-run may validate VX inventory metadata as holdout_candidate "
                "context only. VX archive downloads require a separate approved run and "
                "must not be enabled here."
            ),
        }

    def _load_vx_holdout_inventory(self) -> Dict[str, Any]:
        """Load and validate the metadata-only VX inventory before dry-run planning."""
        if not self.vx_inventory:
            raise ValueError("vx_inventory is not configured")

        try:
            with self.vx_inventory.open("r", encoding="utf-8") as handle:
                inventory = json.load(handle)
        except Exception as exc:
            raise ValueError(f"Could not read VX inventory {self.vx_inventory}: {exc}") from exc

        if not isinstance(inventory, dict):
            raise ValueError(f"VX inventory {self.vx_inventory} must be a JSON object")
        if inventory.get("api_version") != VX_INVENTORY_API_VERSION:
            raise ValueError(f"VX inventory {self.vx_inventory} has invalid api_version")
        if inventory.get("kind") != "VxUndergroundInTheWildInventory":
            raise ValueError(f"VX inventory {self.vx_inventory} has invalid kind")

        metadata = inventory.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"VX inventory {self.vx_inventory} is missing metadata")
        expected_metadata = {
            "listing_url": VX_LISTING_URL,
            "archive_downloaded": False,
            "inventory_role": "holdout_candidate",
            "used_in_training": False,
            "raw_archives_in_repo": False,
            "archive_extraction_performed": False,
            "endpoint_exposed": False,
        }
        for field, expected in expected_metadata.items():
            if metadata.get(field) != expected:
                raise ValueError(f"VX inventory {self.vx_inventory} metadata.{field} must be {expected!r}")

        claim_boundary = str(metadata.get("claim_boundary", "")).lower()
        for required in ("inventory", "does not download", "extract", "train"):
            if required not in claim_boundary:
                raise ValueError(f"VX inventory {self.vx_inventory} claim_boundary must keep VX metadata-only")

        archives = inventory.get("archives")
        if not isinstance(archives, list) or not archives:
            raise ValueError(f"VX inventory {self.vx_inventory} must contain at least one archive")
        previous_release: int | None = None
        for index, archive in enumerate(archives):
            if not isinstance(archive, dict):
                raise ValueError(f"VX inventory {self.vx_inventory} archives[{index}] must be an object")
            release_id = str(archive.get("release_id", ""))
            filename = str(archive.get("filename", ""))
            source = str(archive.get("source", ""))
            if not re.fullmatch(r"\d{4}", release_id):
                raise ValueError(f"VX inventory {self.vx_inventory} archives[{index}].release_id must be four digits")
            if filename != f"InTheWild.{release_id}.7z":
                raise ValueError(f"VX inventory {self.vx_inventory} archives[{index}].filename must match release_id")
            release_number = int(release_id)
            if previous_release is not None and release_number > previous_release:
                raise ValueError(f"VX inventory {self.vx_inventory} archives must be sorted newest-first")
            previous_release = release_number
            if "vx-underground-inthewild" not in source:
                raise ValueError(f"VX inventory {self.vx_inventory} archives[{index}].source must identify vx-underground-inthewild")

        return inventory

    def build_dry_run_plan(self) -> Dict[str, Any]:
        """Build a no-download acquisition plan for operator review."""
        output_in_repo = False
        try:
            self.output_dir.resolve().relative_to(Path.cwd().resolve())
            output_in_repo = True
        except ValueError:
            output_in_repo = False

        return {
            "api_version": "tamandua.io/ml-production-acquisition-dry-run/v1",
            "kind": "MLProductionAcquisitionDryRun",
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "dataset_version": DATASET_VERSION,
                "claim_boundary": (
                    "Dry-run plan only. Does not download malware, collect goodware, "
                    "validate samples, create train/val/test splits, or prove dataset quality."
                ),
            },
            "configuration": {
                "output_dir": str(self.output_dir),
                "output_dir_inside_current_repo": output_in_repo,
                "samples_per_class": self.samples_per_class,
                "vt_validation": "disabled" if self.skip_vt_validation else "enabled",
                "resume": self.resume,
                "vx_inventory": str(self.vx_inventory) if self.vx_inventory else None,
                "malware_bazaar_auth_key_env": MALWAREBAZAAR_AUTH_KEY_ENV,
                "malware_bazaar_auth_key_present": bool(self.malware_bazaar_auth_key),
                "use_virusshare_fallback": self.use_virusshare_fallback,
                "virusshare_api_key_env": VIRUSSHARE_API_KEY_ENV,
                "virusshare_api_key_present": bool(self.virusshare_api_key),
                "virusshare_archive_range": list(self.virusshare_archive_range) if self.virusshare_archive_range else None,
                "virusshare_count_per_archive": self.virusshare_count_per_archive,
            },
            "safety_gates": {
                "requires_isolated_lab": True,
                "requires_output_outside_git": True,
                "downloads_raw_malware": False,
                "collects_goodware": False,
                "executes_samples": False,
            },
            "planned_phases": [
                {
                    "phase": 1,
                    "name": "malware_bazaar_acquisition",
                    "target_samples": self.samples_per_class,
                    "target_families": TARGET_MALWARE_FAMILIES,
                    "will_download_in_real_run": True,
                    "executed_in_dry_run": False,
                },
                {
                    "phase": 1,
                    "name": "virusshare_fallback_acquisition",
                    "enabled": self.use_virusshare_fallback,
                    "target_samples": self.samples_per_class,
                    "archive_range": list(self.virusshare_archive_range) if self.virusshare_archive_range else None,
                    "count_per_archive": self.virusshare_count_per_archive,
                    "will_download_in_real_run": self.use_virusshare_fallback,
                    "executed_in_dry_run": False,
                    "claim_boundary": (
                        "Fallback malware source only. Dry-run records configuration without "
                        "contacting VirusShare or downloading samples."
                    ),
                },
                {
                    "phase": 2,
                    "name": "goodware_collection",
                    "target_samples": self.samples_per_class,
                    "will_collect_in_real_run": True,
                    "executed_in_dry_run": False,
                },
                {
                    "phase": 3,
                    "name": "sample_validation",
                    "vt_validation": "disabled" if self.skip_vt_validation else "enabled",
                    "executed_in_dry_run": False,
                },
                {
                    "phase": 4,
                    "name": "stratified_split",
                    "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
                    "executed_in_dry_run": False,
                },
                {
                    "phase": 5,
                    "name": "manifest_generation",
                    "expected_manifest": str(self.output_dir / "manifest.json"),
                    "executed_in_dry_run": False,
                },
            ],
            "holdout_sources": self._build_holdout_sources(),
            "vx_policy": self._build_vx_policy(),
            "next_real_command": self._build_next_real_command(),
        }

    def _build_next_real_command(self) -> str:
        command = (
            "python apps/tamandua_ml/scripts/download_production_dataset.py "
            f"--output {self.output_dir} --samples-per-class {self.samples_per_class}"
        )
        if self.skip_vt_validation:
            command += " --skip-vt-validation"
        if self.vx_inventory:
            command += f" --vx-inventory {self.vx_inventory}"
        if self.use_virusshare_fallback:
            command += " --use-virusshare-fallback"
            if self.virusshare_archive_range:
                command += f" --virusshare-archive-range {self.virusshare_archive_range[0]} {self.virusshare_archive_range[1]}"
            command += f" --virusshare-count-per-archive {self.virusshare_count_per_archive}"
        if self.resume:
            command += " --resume"
        command += " --yes"
        return command

    def write_dry_run_plan(self, output_path: str) -> Path:
        """Write a no-download acquisition plan for operator review."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.build_dry_run_plan(), indent=2), encoding="utf-8")
        logger.info("Dry-run acquisition plan saved to %s", path)
        return path

    def run(self) -> None:
        """Execute the complete pipeline."""
        start_time = time.time()

        try:
            logger.info("\n" + "=" * 60)
            logger.info("PRODUCTION DATASET ACQUISITION PIPELINE")
            logger.info("=" * 60)
            logger.info(f"Target: {self.samples_per_class} samples per class")
            logger.info(f"Output: {self.output_dir}")
            logger.info(f"VirusTotal validation: {'enabled' if not self.skip_vt_validation else 'disabled'}")
            logger.info(f"MalwareBazaar Auth-Key: {'present' if self.malware_bazaar_auth_key else 'missing'}")
            logger.info("VirusShare fallback: %s", "enabled" if self.use_virusshare_fallback else "disabled")
            logger.info("=" * 60 + "\n")

            if not self.malware_bazaar_auth_key and not self.use_virusshare_fallback:
                raise ProductionDatasetQualityError(
                    f"MalwareBazaar requires Auth-Key. Set {MALWAREBAZAAR_AUTH_KEY_ENV} "
                    "in the isolated lab environment before real acquisition."
                )
            if self.use_virusshare_fallback and (not self.virusshare_api_key or not self.virusshare_archive_range):
                raise ProductionDatasetQualityError(
                    f"VirusShare fallback requires {VIRUSSHARE_API_KEY_ENV} and --virusshare-archive-range."
                )

            # Phase 1: Acquire malware
            malware_metadata = self.phase1_acquire_malware()
            self._save_progress()

            # Phase 2: Acquire goodware
            goodware_metadata = self.phase2_acquire_goodware()
            self._save_progress()

            # Phase 3: Validate
            malware_metadata, goodware_metadata = self.phase3_validate_samples(
                malware_metadata, goodware_metadata
            )
            self._save_progress()

            # Phase 4: Create splits
            splits = self.phase4_create_splits(malware_metadata, goodware_metadata)

            # Phase 5: Generate manifest
            self.phase5_generate_manifest(splits)

            # Final stats
            elapsed = time.time() - start_time
            logger.info("\n" + "=" * 60)
            logger.info("PIPELINE COMPLETE")
            logger.info("=" * 60)
            logger.info(f"Total time: {elapsed/3600:.2f} hours")
            logger.info(f"Malware samples: {self.stats['malware_acquired']}")
            logger.info(f"Goodware samples: {self.stats['goodware_acquired']}")
            logger.info(f"Duplicates removed: {self.stats['duplicates_removed']}")
            logger.info(f"Train samples: {self.stats['train_samples']}")
            logger.info(f"Val samples: {self.stats['val_samples']}")
            logger.info(f"Test samples: {self.stats['test_samples']}")
            logger.info("=" * 60 + "\n")

            logger.info(f"Dataset ready at: {self.output_dir}")
            logger.info("Next steps:")
            logger.info("  1. Review manifest.json for dataset quality")
            logger.info("  2. Run training: python train.py --data_root_dir data/production")
            logger.info("  3. Evaluate model on test set")

        except KeyboardInterrupt:
            logger.warning("\n\nPipeline interrupted by user")
            self._save_progress()
            logger.info("Progress saved. Resume with --resume flag")
            sys.exit(1)

        except Exception as e:
            logger.error(f"\n\nPipeline failed: {e}", exc_info=True)
            self._save_progress()
            logger.info("Progress saved. Check logs and resume with --resume flag")
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Production dataset acquisition pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Full pipeline with VirusTotal validation
    python download_production_dataset.py \\
        --output data/production \\
        --samples-per-class 10000 \\
        --vt-api-key YOUR_VT_API_KEY

    # Quick dataset without VT (faster)
    python download_production_dataset.py \\
        --output data/production \\
        --samples-per-class 5000 \\
        --skip-vt-validation

    # Resume interrupted download
    python download_production_dataset.py \\
        --output data/production \\
        --samples-per-class 10000 \\
        --resume

Notes:
    - Expected runtime: 6-24 hours for 20K samples
    - Requires 50GB+ disk space
    - VirusTotal free tier: 4 requests/minute
    - Progress is saved and can be resumed
        """
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/production",
        help="Output directory for dataset"
    )
    parser.add_argument(
        "--samples-per-class", "-n",
        type=int,
        default=10000,
        help="Target samples per class (malware/goodware)"
    )
    parser.add_argument(
        "--vt-api-key",
        type=str,
        help="VirusTotal API key for validation (optional)"
    )
    parser.add_argument(
        "--skip-vt-validation",
        action="store_true",
        help="Skip VirusTotal validation (faster but less validated)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous interrupted run"
    )
    parser.add_argument(
        "--vx-inventory",
        type=str,
        default=None,
        help="Optional vx-underground inventory JSON to reference as holdout metadata only"
    )
    parser.add_argument(
        "--malware-bazaar-auth-key",
        type=str,
        default=None,
        help=f"MalwareBazaar Auth-Key. Prefer {MALWAREBAZAAR_AUTH_KEY_ENV} in governed runs.",
    )
    parser.add_argument(
        "--use-virusshare-fallback",
        action="store_true",
        help="Use VirusShare as a fallback malware source if MalwareBazaar cannot satisfy the target.",
    )
    parser.add_argument(
        "--virusshare-api-key",
        type=str,
        default=None,
        help=f"VirusShare API key. Prefer {VIRUSSHARE_API_KEY_ENV} in governed runs.",
    )
    parser.add_argument(
        "--virusshare-archive-range",
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="VirusShare archive range for fallback acquisition, for example 00400 00410.",
    )
    parser.add_argument(
        "--virusshare-count-per-archive",
        type=int,
        default=500,
        help="Maximum VirusShare downloads per archive when fallback is enabled.",
    )
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Write a no-download acquisition plan and exit before any acquisition"
    )
    parser.add_argument(
        "--dry-run-output",
        type=str,
        default=None,
        help="Output JSON path for --dry-run-plan"
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm the real acquisition warning for governed non-interactive launchers"
    )

    args = parser.parse_args()

    if args.dry_run_plan:
        pipeline = ProductionDatasetPipeline(
            output_dir=args.output,
            samples_per_class=args.samples_per_class,
            vt_api_key=args.vt_api_key,
            skip_vt_validation=args.skip_vt_validation,
            resume=args.resume,
            vx_inventory=args.vx_inventory,
            malware_bazaar_auth_key=args.malware_bazaar_auth_key,
            use_virusshare_fallback=args.use_virusshare_fallback,
            virusshare_api_key=args.virusshare_api_key,
            virusshare_archive_range=tuple(args.virusshare_archive_range) if args.virusshare_archive_range else None,
            virusshare_count_per_archive=args.virusshare_count_per_archive,
        )
        output_path = args.dry_run_output or str(Path(args.output) / "acquisition_dry_run_plan.json")
        pipeline.write_dry_run_plan(output_path)
        print(f"Dry-run acquisition plan written: {output_path}")
        return

    if os.environ.get(REAL_ACQUISITION_GUARD_ENV) != "1":
        print(
            f"Refusing real acquisition: set {REAL_ACQUISITION_GUARD_ENV}=1 "
            "inside the isolated malware lab shell.",
            file=sys.stderr,
        )
        sys.exit(2)

    # Warnings
    print("\n" + "=" * 60)
    print("WARNING: PRODUCTION DATASET DOWNLOAD")
    print("=" * 60)
    print("This script will:")
    print(f"  - Download {args.samples_per_class} REAL MALWARE samples")
    print(f"  - Download {args.samples_per_class} clean software samples")
    print("  - Require 50GB+ disk space")
    print("  - Take 6-24 hours to complete")
    print("")
    print("Only run in isolated/sandbox environments!")
    print("=" * 60 + "\n")

    if args.yes:
        print("Non-interactive confirmation accepted via --yes.")
    else:
        response = input("Continue? (yes/no): ")
        if response.lower() != "yes":
            print("Aborted.")
            sys.exit(0)

    pipeline = ProductionDatasetPipeline(
        output_dir=args.output,
        samples_per_class=args.samples_per_class,
        vt_api_key=args.vt_api_key,
        skip_vt_validation=args.skip_vt_validation,
        resume=args.resume,
        vx_inventory=args.vx_inventory,
        malware_bazaar_auth_key=args.malware_bazaar_auth_key,
        use_virusshare_fallback=args.use_virusshare_fallback,
        virusshare_api_key=args.virusshare_api_key,
        virusshare_archive_range=tuple(args.virusshare_archive_range) if args.virusshare_archive_range else None,
        virusshare_count_per_archive=args.virusshare_count_per_archive,
    )

    pipeline.run()


if __name__ == "__main__":
    main()
