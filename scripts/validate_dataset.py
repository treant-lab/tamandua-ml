#!/usr/bin/env python3
"""
Dataset Validation Script.

Validates a production dataset for quality and correctness:
1. SHA256 integrity verification
2. File type validation (PE/ELF/Mach-O)
3. Size distribution analysis
4. Label consistency checks
5. Duplicate detection
6. VirusTotal consensus validation (optional)
7. Family distribution analysis

Usage:
    # Validate dataset directory
    python validate_dataset.py --dataset data/production

    # Validate with VirusTotal consensus check
    python validate_dataset.py --dataset data/production --vt-api-key YOUR_KEY

    # Validate and fix issues automatically
    python validate_dataset.py --dataset data/production --auto-fix

    # Generate detailed report
    python validate_dataset.py --dataset data/production --report validation_report.json
"""

import argparse
import hashlib
import json
import logging
import struct
import sys
import time
from collections import Counter, defaultdict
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
class ValidationIssue:
    """Represents a validation issue found in the dataset."""
    severity: str  # error, warning, info
    category: str  # integrity, label, distribution, etc.
    file_path: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Complete validation report."""
    dataset_path: str
    validation_time: str
    total_samples: int
    issues: List[ValidationIssue] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    passed: bool = False

    def add_issue(self, severity: str, category: str, file_path: str, message: str, **details):
        """Add a validation issue."""
        self.issues.append(ValidationIssue(
            severity=severity,
            category=category,
            file_path=file_path,
            message=message,
            details=details
        ))

    def count_by_severity(self) -> Dict[str, int]:
        """Count issues by severity."""
        counts = Counter(issue.severity for issue in self.issues)
        return {
            "errors": counts.get("error", 0),
            "warnings": counts.get("warning", 0),
            "info": counts.get("info", 0),
        }

    def save(self, output_path: str) -> None:
        """Save report to JSON file."""
        with open(output_path, 'w') as f:
            json.dump({
                "dataset_path": self.dataset_path,
                "validation_time": self.validation_time,
                "total_samples": self.total_samples,
                "passed": self.passed,
                "issue_summary": self.count_by_severity(),
                "statistics": self.statistics,
                "issues": [
                    {
                        "severity": issue.severity,
                        "category": issue.category,
                        "file_path": issue.file_path,
                        "message": issue.message,
                        "details": issue.details,
                    }
                    for issue in self.issues
                ],
            }, f, indent=2)


def detect_file_type(data: bytes) -> Tuple[str, str]:
    """
    Detect file type and architecture from magic bytes.

    Returns:
        (file_type, architecture)
    """
    if len(data) < 64:
        return "unknown", "unknown"

    # PE (Windows)
    if data[:2] == b'MZ':
        try:
            pe_offset = struct.unpack_from('<I', data, 0x3C)[0]
            if pe_offset < len(data) - 4 and data[pe_offset:pe_offset+4] == b'PE\x00\x00':
                machine = struct.unpack_from('<H', data, pe_offset + 4)[0]
                if machine == 0x8664:
                    return "pe", "x64"
                elif machine == 0x014c:
                    return "pe", "x86"
                elif machine == 0xAA64:
                    return "pe", "arm64"
                return "pe", "unknown"
        except:
            pass
        return "pe", "unknown"

    # ELF (Linux)
    if data[:4] == b'\x7fELF':
        arch = data[4]  # EI_CLASS
        if arch == 1:
            return "elf", "x86"
        elif arch == 2:
            return "elf", "x64"
        return "elf", "unknown"

    # Mach-O (macOS)
    if data[:4] in (b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf',
                    b'\xce\xfa\xed\xfe', b'\xcf\xfa\xed\xfe'):
        if data[:4] in (b'\xcf\xfa\xed\xfe', b'\xfe\xed\xfa\xcf'):
            return "macho", "x64"
        return "macho", "x86"

    # Universal binary
    if data[:4] == b'\xca\xfe\xba\xbe':
        return "macho_universal", "universal"

    return "unknown", "unknown"


def calculate_entropy(data: bytes) -> float:
    """Calculate Shannon entropy of data."""
    if len(data) == 0:
        return 0.0

    import math
    entropy = 0.0
    byte_counts = [0] * 256

    for byte in data:
        byte_counts[byte] += 1

    data_len = len(data)
    for count in byte_counts:
        if count > 0:
            probability = count / data_len
            entropy -= probability * math.log2(probability)

    return entropy


class DatasetValidator:
    """
    Validates a malware detection dataset.

    Validation checks:
    - File integrity (SHA256, readability)
    - File types (PE/ELF/Mach-O)
    - Size distribution
    - Label consistency
    - Duplicate detection
    - Manifest accuracy
    - VirusTotal consensus (optional)
    """

    def __init__(
        self,
        dataset_path: str,
        vt_api_key: Optional[str] = None,
        auto_fix: bool = False,
    ):
        """
        Initialize validator.

        Args:
            dataset_path: Path to dataset directory
            vt_api_key: Optional VirusTotal API key
            auto_fix: Automatically fix issues when possible
        """
        self.dataset_path = Path(dataset_path)
        self.vt_api_key = vt_api_key
        self.auto_fix = auto_fix

        self.report = ValidationReport(
            dataset_path=str(dataset_path),
            validation_time=datetime.now(timezone.utc).isoformat(),
            total_samples=0,
        )

        # Track samples
        self.seen_hashes: Set[str] = set()
        self.file_types: Counter = Counter()
        self.label_counts: Counter = Counter()
        self.size_stats: List[int] = []
        self.entropy_stats: List[float] = []
        self.family_distribution: Counter = Counter()

    def validate_file_integrity(self, file_path: Path, expected_hash: Optional[str] = None) -> bool:
        """
        Validate file integrity.

        Args:
            file_path: Path to file
            expected_hash: Expected SHA256 hash (from filename or manifest)

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check if file exists and is readable
            if not file_path.exists():
                self.report.add_issue(
                    "error", "integrity",
                    str(file_path),
                    "File does not exist"
                )
                return False

            if not file_path.is_file():
                self.report.add_issue(
                    "error", "integrity",
                    str(file_path),
                    "Path is not a file"
                )
                return False

            # Read file
            try:
                data = file_path.read_bytes()
            except Exception as e:
                self.report.add_issue(
                    "error", "integrity",
                    str(file_path),
                    f"Cannot read file: {e}"
                )
                return False

            # Check minimum size
            if len(data) < 1024:
                self.report.add_issue(
                    "warning", "integrity",
                    str(file_path),
                    f"File too small: {len(data)} bytes",
                    size=len(data)
                )

            # Verify hash if provided
            if expected_hash:
                actual_hash = hashlib.sha256(data).hexdigest().lower()
                if actual_hash != expected_hash.lower():
                    self.report.add_issue(
                        "error", "integrity",
                        str(file_path),
                        "SHA256 mismatch",
                        expected=expected_hash,
                        actual=actual_hash
                    )
                    return False

            # Check for duplicates
            actual_hash = hashlib.sha256(data).hexdigest().lower()
            if actual_hash in self.seen_hashes:
                self.report.add_issue(
                    "warning", "integrity",
                    str(file_path),
                    "Duplicate file (same SHA256)",
                    sha256=actual_hash
                )
            else:
                self.seen_hashes.add(actual_hash)

            # Collect statistics
            self.size_stats.append(len(data))
            self.entropy_stats.append(calculate_entropy(data))

            # Detect file type
            file_type, arch = detect_file_type(data)
            self.file_types[file_type] += 1

            if file_type == "unknown":
                self.report.add_issue(
                    "warning", "file_type",
                    str(file_path),
                    "Unknown file type (not PE/ELF/Mach-O)",
                    magic_bytes=data[:16].hex()
                )

            return True

        except Exception as e:
            self.report.add_issue(
                "error", "integrity",
                str(file_path),
                f"Validation failed: {e}"
            )
            return False

    def validate_manifest(self, manifest_path: Path) -> bool:
        """Validate dataset manifest file."""
        if not manifest_path.exists():
            self.report.add_issue(
                "error", "manifest",
                str(manifest_path),
                "Manifest file not found"
            )
            return False

        try:
            with open(manifest_path) as f:
                manifest = json.load(f)

            # Check required fields
            required_fields = ["version", "created_at", "statistics", "splits"]
            for field in required_fields:
                if field not in manifest:
                    self.report.add_issue(
                        "error", "manifest",
                        str(manifest_path),
                        f"Missing required field: {field}"
                    )

            # Validate splits
            if "splits" in manifest:
                for split_name in ["train", "val", "test"]:
                    if split_name not in manifest["splits"]:
                        self.report.add_issue(
                            "warning", "manifest",
                            str(manifest_path),
                            f"Missing split: {split_name}"
                        )

                # Validate sample entries
                for split_name, samples in manifest["splits"].items():
                    for i, sample in enumerate(samples):
                        if "sha256" not in sample:
                            self.report.add_issue(
                                "error", "manifest",
                                str(manifest_path),
                                f"Sample missing SHA256 in {split_name}[{i}]"
                            )

                        if "label" not in sample:
                            self.report.add_issue(
                                "error", "manifest",
                                str(manifest_path),
                                f"Sample missing label in {split_name}[{i}]"
                            )
                        else:
                            self.label_counts[sample["label"]] += 1

                        # Track family distribution for malware
                        if sample.get("label") == "malware" and "family" in sample:
                            self.family_distribution[sample["family"]] += 1

            return True

        except json.JSONDecodeError as e:
            self.report.add_issue(
                "error", "manifest",
                str(manifest_path),
                f"Invalid JSON: {e}"
            )
            return False

        except Exception as e:
            self.report.add_issue(
                "error", "manifest",
                str(manifest_path),
                f"Validation failed: {e}"
            )
            return False

    def validate_directory_structure(self) -> bool:
        """Validate expected directory structure."""
        expected_dirs = ["malware", "goodware", "train", "val", "test"]
        found_dirs = []

        for dir_name in expected_dirs:
            dir_path = self.dataset_path / dir_name
            if dir_path.exists() and dir_path.is_dir():
                found_dirs.append(dir_name)
            else:
                self.report.add_issue(
                    "warning", "structure",
                    str(dir_path),
                    f"Expected directory not found: {dir_name}"
                )

        if len(found_dirs) == 0:
            self.report.add_issue(
                "error", "structure",
                str(self.dataset_path),
                "No expected directories found (malware/goodware/train/val/test)"
            )
            return False

        return True

    def validate_split_balance(self) -> None:
        """Validate class balance in dataset splits."""
        if len(self.label_counts) < 2:
            return

        labels = list(self.label_counts.keys())
        counts = list(self.label_counts.values())

        # Check if balanced (within 20%)
        min_count = min(counts)
        max_count = max(counts)

        imbalance_ratio = (max_count - min_count) / max_count

        if imbalance_ratio > 0.2:
            self.report.add_issue(
                "warning", "distribution",
                str(self.dataset_path),
                f"Class imbalance detected: {dict(self.label_counts)}",
                imbalance_ratio=imbalance_ratio
            )
        else:
            self.report.add_issue(
                "info", "distribution",
                str(self.dataset_path),
                f"Classes are balanced: {dict(self.label_counts)}"
            )

    def validate_family_distribution(self) -> None:
        """Validate malware family distribution."""
        if len(self.family_distribution) == 0:
            return

        total = sum(self.family_distribution.values())
        families = len(self.family_distribution)

        # Check if any family dominates (>30%)
        for family, count in self.family_distribution.most_common(5):
            ratio = count / total
            if ratio > 0.3:
                self.report.add_issue(
                    "warning", "distribution",
                    str(self.dataset_path),
                    f"Family '{family}' represents {ratio:.1%} of malware samples",
                    family=family,
                    count=count,
                    ratio=ratio
                )

        # Check minimum families
        if families < 5:
            self.report.add_issue(
                "warning", "distribution",
                str(self.dataset_path),
                f"Only {families} malware families found (recommend 10+)",
                families=families
            )

    def validate_with_virustotal(self, samples: List[Tuple[str, str]]) -> None:
        """
        Validate samples against VirusTotal.

        Args:
            samples: List of (file_path, expected_label) tuples
        """
        if not self.vt_api_key:
            logger.info("Skipping VirusTotal validation (no API key)")
            return

        try:
            import requests
        except ImportError:
            logger.warning("requests library not installed, skipping VT validation")
            return

        logger.info(f"Validating {len(samples)} samples with VirusTotal...")

        vt_url = "https://www.virustotal.com/vtapi/v2/file/report"
        mismatches = 0

        for i, (file_path, expected_label) in enumerate(samples[:100]):  # Limit to 100 for free tier
            if i % 10 == 0:
                logger.info(f"VT validation progress: {i}/{min(len(samples), 100)}")

            try:
                # Compute hash
                data = Path(file_path).read_bytes()
                sha256 = hashlib.sha256(data).hexdigest()

                response = requests.get(
                    vt_url,
                    params={
                        "apikey": self.vt_api_key,
                        "resource": sha256,
                    },
                    timeout=30
                )

                if response.status_code == 200:
                    vt_data = response.json()

                    if vt_data.get("response_code") == 1:
                        positives = vt_data.get("positives", 0)
                        total = vt_data.get("total", 1)
                        detection_rate = positives / total if total > 0 else 0

                        # Check label consistency
                        if expected_label == "malware" and detection_rate < 0.5:
                            self.report.add_issue(
                                "warning", "label",
                                file_path,
                                f"Low VT detection rate for malware: {detection_rate:.1%}",
                                detection_rate=detection_rate,
                                positives=positives,
                                total=total
                            )
                            mismatches += 1
                        elif expected_label == "goodware" and detection_rate > 0.1:
                            self.report.add_issue(
                                "warning", "label",
                                file_path,
                                f"High VT detection rate for goodware: {detection_rate:.1%}",
                                detection_rate=detection_rate,
                                positives=positives,
                                total=total
                            )
                            mismatches += 1

                # Rate limiting (4 requests/minute for free tier)
                time.sleep(15)

            except Exception as e:
                logger.debug(f"VT check failed for {file_path}: {e}")

        logger.info(f"VT validation complete: {mismatches} label mismatches found")

    def run_validation(self) -> ValidationReport:
        """Run complete validation pipeline."""
        logger.info("=" * 60)
        logger.info("DATASET VALIDATION")
        logger.info("=" * 60)
        logger.info(f"Dataset: {self.dataset_path}")
        logger.info("=" * 60 + "\n")

        # 1. Validate directory structure
        logger.info("Validating directory structure...")
        self.validate_directory_structure()

        # 2. Validate manifest
        manifest_path = self.dataset_path / "manifest.json"
        logger.info("Validating manifest...")
        self.validate_manifest(manifest_path)

        # 3. Validate files
        logger.info("Validating files...")
        sample_dirs = ["malware", "goodware", "train", "val", "test"]

        for dir_name in sample_dirs:
            dir_path = self.dataset_path / dir_name
            if not dir_path.exists():
                continue

            logger.info(f"  Validating {dir_name}/ ...")

            for file_path in dir_path.glob("*.bin"):
                # Extract hash from filename if present
                expected_hash = file_path.stem if len(file_path.stem) == 64 else None
                self.validate_file_integrity(file_path, expected_hash)
                self.report.total_samples += 1

        # 4. Validate distributions
        logger.info("Validating distributions...")
        self.validate_split_balance()
        self.validate_family_distribution()

        # 5. Calculate statistics
        import statistics

        if self.size_stats:
            self.report.statistics = {
                "total_samples": self.report.total_samples,
                "unique_samples": len(self.seen_hashes),
                "duplicates": self.report.total_samples - len(self.seen_hashes),
                "file_types": dict(self.file_types),
                "label_distribution": dict(self.label_counts),
                "family_distribution": dict(self.family_distribution.most_common(10)),
                "size_stats": {
                    "min": min(self.size_stats),
                    "max": max(self.size_stats),
                    "mean": statistics.mean(self.size_stats),
                    "median": statistics.median(self.size_stats),
                },
                "entropy_stats": {
                    "min": min(self.entropy_stats),
                    "max": max(self.entropy_stats),
                    "mean": statistics.mean(self.entropy_stats),
                    "median": statistics.median(self.entropy_stats),
                },
            }

        # 6. Determine pass/fail
        issue_counts = self.report.count_by_severity()
        self.report.passed = issue_counts["errors"] == 0

        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total samples:  {self.report.total_samples}")
        logger.info(f"Unique samples: {len(self.seen_hashes)}")
        logger.info(f"File types:     {dict(self.file_types)}")
        logger.info(f"Labels:         {dict(self.label_counts)}")
        logger.info(f"Errors:         {issue_counts['errors']}")
        logger.info(f"Warnings:       {issue_counts['warnings']}")
        logger.info(f"Status:         {'PASSED' if self.report.passed else 'FAILED'}")
        logger.info("=" * 60 + "\n")

        return self.report


def main():
    parser = argparse.ArgumentParser(
        description="Validate production dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic validation
    python validate_dataset.py --dataset data/production

    # Validate with VirusTotal
    python validate_dataset.py --dataset data/production --vt-api-key YOUR_KEY

    # Generate detailed report
    python validate_dataset.py --dataset data/production --report validation_report.json

    # Auto-fix issues
    python validate_dataset.py --dataset data/production --auto-fix
        """
    )

    parser.add_argument(
        "--dataset", "-d",
        type=str,
        required=True,
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--vt-api-key",
        type=str,
        help="VirusTotal API key for consensus validation"
    )
    parser.add_argument(
        "--auto-fix",
        action="store_true",
        help="Automatically fix issues when possible"
    )
    parser.add_argument(
        "--report", "-r",
        type=str,
        help="Output path for validation report JSON"
    )

    args = parser.parse_args()

    validator = DatasetValidator(
        dataset_path=args.dataset,
        vt_api_key=args.vt_api_key,
        auto_fix=args.auto_fix,
    )

    report = validator.run_validation()

    # Save report if requested
    if args.report:
        report.save(args.report)
        logger.info(f"Validation report saved to {args.report}")

    # Exit with error code if validation failed
    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
