"""
Dataset management API endpoints for Tamandua ML Service.

Provides endpoints for:
- Listing available datasets (GET /api/v1/datasets)
- Getting dataset statistics (GET /api/v1/datasets/{name}/stats)
- Validating a dataset (POST /api/v1/datasets/validate)
- Creating train/val/test splits (POST /api/v1/datasets/split)
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from src.api.auth import verify_api_key

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/datasets")

# Default base directory for datasets
_DATASETS_BASE = Path(os.environ.get("TAMANDUA_ML_DATA_DIR", "data"))


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class ClassDistribution(BaseModel):
    """Per-class sample counts."""

    malware: int = 0
    benign: int = 0
    ratio: float = Field(default=0.0, description="malware / benign ratio")


class DatasetInfo(BaseModel):
    """Summary of a single dataset."""

    name: str
    path: str
    format: str = Field(default="directory", description="Dataset format: directory, ember, sorel")
    total_samples: int = 0
    classes: ClassDistribution = Field(default_factory=ClassDistribution)
    families: dict[str, int] = Field(default_factory=dict, description="Top malware families and counts")
    has_manifest: bool = False
    size_bytes: int = 0


class DatasetListResponse(BaseModel):
    """Response for GET /datasets."""

    datasets: list[DatasetInfo]
    total: int


class DatasetStatsResponse(BaseModel):
    """Detailed statistics for a dataset."""

    name: str
    path: str
    total_samples: int
    classes: ClassDistribution
    families: dict[str, int]
    sources: dict[str, int] = Field(default_factory=dict)
    file_types: dict[str, int] = Field(default_factory=dict)
    size_stats: dict[str, Any] = Field(default_factory=dict)
    has_manifest: bool = False
    manifest_created: str | None = None
    manifest_updated: str | None = None


class ValidationIssue(BaseModel):
    """A single validation issue."""

    severity: str = Field(description="error | warning | info")
    message: str


class ValidateRequest(BaseModel):
    """Body for POST /validate."""

    dataset_name: str = Field(..., description="Name of the dataset to validate.")
    check_integrity: bool = Field(default=True, description="Verify file read integrity.")
    check_balance: bool = Field(default=True, description="Warn on class imbalance.")
    max_imbalance_ratio: float = Field(default=3.0, description="Max acceptable malware/benign ratio.")


class ValidateResponse(BaseModel):
    """Response for POST /validate."""

    dataset_name: str
    valid: bool
    issues: list[ValidationIssue]
    samples_checked: int


class SplitRequest(BaseModel):
    """Body for POST /split."""

    dataset_name: str = Field(..., description="Name of the dataset to split.")
    train_ratio: float = Field(default=0.8, ge=0.1, le=0.95, description="Fraction for training.")
    val_ratio: float = Field(default=0.1, ge=0.0, le=0.5, description="Fraction for validation.")
    test_ratio: float = Field(default=0.1, ge=0.0, le=0.5, description="Fraction for testing.")
    stratify: bool = Field(default=True, description="Stratify by label.")
    seed: int = Field(default=42, description="Random seed for reproducibility.")


class SplitResponse(BaseModel):
    """Response for POST /split."""

    dataset_name: str
    splits: dict[str, int]
    stratified: bool
    seed: int
    split_file: str


# ---------------------------------------------------------------------------
# Dataset discovery helpers
# ---------------------------------------------------------------------------


def _discover_datasets() -> list[DatasetInfo]:
    """Scan the data directory for available datasets."""
    datasets: list[DatasetInfo] = []

    if not _DATASETS_BASE.exists():
        return datasets

    for entry in sorted(_DATASETS_BASE.iterdir()):
        if not entry.is_dir():
            continue

        # Skip hidden / __pycache__ directories
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue

        info = _scan_dataset(entry)
        if info is not None:
            datasets.append(info)

    return datasets


def _scan_dataset(path: Path) -> DatasetInfo | None:
    """Inspect a single dataset directory."""
    name = path.name

    # Determine format
    fmt = "directory"
    if (path / "train.csv").exists() or (path / "X_train.dat").exists():
        fmt = "ember"
    elif (path / "meta.db").exists():
        fmt = "sorel"

    # Check for manifest
    manifest_path = path / "manifest.json"
    has_manifest = manifest_path.exists()
    manifest: dict[str, Any] = {}
    if has_manifest:
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    # Count samples
    malware_count = 0
    benign_count = 0

    if manifest:
        stats = manifest.get("stats", {})
        malware_count = stats.get("total_malware", 0)
        benign_count = stats.get("total_clean", 0) or stats.get("total_benign", 0) or stats.get("total_goodware", 0)
    else:
        malware_dir = path / "malware"
        clean_dir = path / "clean"
        goodware_dir = path / "goodware"

        if malware_dir.exists():
            malware_count = _count_files_recursive(malware_dir)
        if clean_dir.exists():
            benign_count = _count_files_recursive(clean_dir)
        elif goodware_dir.exists():
            benign_count = _count_files_recursive(goodware_dir)

    total = malware_count + benign_count
    if total == 0:
        # Not a valid dataset directory
        return None

    ratio = malware_count / max(benign_count, 1)

    families: dict[str, int] = {}
    if manifest:
        families = manifest.get("stats", {}).get("families", {})
    elif (path / "malware").exists():
        for sub in (path / "malware").iterdir():
            if sub.is_dir():
                families[sub.name] = _count_files_recursive(sub)

    # Compute total size
    size_bytes = _dir_size(path)

    return DatasetInfo(
        name=name,
        path=str(path),
        format=fmt,
        total_samples=total,
        classes=ClassDistribution(malware=malware_count, benign=benign_count, ratio=round(ratio, 3)),
        families=dict(sorted(families.items(), key=lambda x: -x[1])[:20]),
        has_manifest=has_manifest,
        size_bytes=size_bytes,
    )


def _get_dataset_path(name: str) -> Path:
    """Resolve a dataset name to its directory path."""
    path = _DATASETS_BASE / name
    if not path.exists() or not path.is_dir():
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
    return path


def _count_files_recursive(directory: Path) -> int:
    """Count files in a directory tree."""
    count = 0
    try:
        for entry in directory.rglob("*"):
            if entry.is_file():
                count += 1
    except PermissionError:
        pass
    return count


def _dir_size(directory: Path) -> int:
    """Compute total size of a directory tree in bytes."""
    total = 0
    try:
        for entry in directory.rglob("*"):
            if entry.is_file():
                total += entry.stat().st_size
    except (PermissionError, OSError):
        pass
    return total


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("", response_model=DatasetListResponse, dependencies=[Depends(verify_api_key)])
async def list_datasets() -> DatasetListResponse:
    """
    List all available datasets.

    Scans the configured data directory for subdirectories containing
    labeled samples (malware/ and clean/ or goodware/ subdirectories,
    or EMBER/SOREL format indicators).
    """
    datasets = _discover_datasets()

    logger.info("Listed datasets", count=len(datasets))

    return DatasetListResponse(
        datasets=datasets,
        total=len(datasets),
    )


@router.get("/{name}/stats", response_model=DatasetStatsResponse, dependencies=[Depends(verify_api_key)])
async def dataset_stats(name: str) -> DatasetStatsResponse:
    """
    Get detailed statistics for a named dataset.

    Returns class distribution, malware family breakdown, file type
    distribution, and file size statistics.
    """
    path = _get_dataset_path(name)
    info = _scan_dataset(path)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' has no samples")

    # Deeper stats from manifest
    manifest: dict[str, Any] = {}
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    # File types and sources from manifest
    sources: dict[str, int] = manifest.get("stats", {}).get("sources", {})

    # Compute file type and size stats by scanning sample entries
    file_types: Counter[str] = Counter()
    sizes: list[int] = []

    samples = manifest.get("samples", {})
    for sample in samples.values():
        ft = sample.get("file_type", "unknown")
        if ft:
            file_types[ft] += 1
        sz = sample.get("file_size", 0)
        if sz > 0:
            sizes.append(sz)

    # If no manifest, scan the directory
    if not file_types:
        for bin_file in path.rglob("*.bin"):
            try:
                with open(bin_file, "rb") as f:
                    magic = f.read(4)
                if magic[:2] == b"MZ":
                    file_types["pe"] += 1
                elif magic[:4] == b"\x7fELF":
                    file_types["elf"] += 1
                else:
                    file_types["other"] += 1
                sizes.append(bin_file.stat().st_size)
            except (OSError, PermissionError):
                continue

    size_stats: dict[str, Any] = {}
    if sizes:
        import statistics

        size_stats = {
            "min_bytes": min(sizes),
            "max_bytes": max(sizes),
            "mean_bytes": int(statistics.mean(sizes)),
            "median_bytes": int(statistics.median(sizes)),
            "total_bytes": sum(sizes),
        }

    return DatasetStatsResponse(
        name=name,
        path=str(path),
        total_samples=info.total_samples,
        classes=info.classes,
        families=info.families,
        sources=dict(sources),
        file_types=dict(file_types),
        size_stats=size_stats,
        has_manifest=info.has_manifest,
        manifest_created=manifest.get("created"),
        manifest_updated=manifest.get("last_updated"),
    )


@router.post("/validate", response_model=ValidateResponse, dependencies=[Depends(verify_api_key)])
async def validate_dataset(request: ValidateRequest) -> ValidateResponse:
    """
    Validate a dataset for training readiness.

    Checks performed:
    - File read integrity (can each sample be opened and read)
    - Class balance (warns if the ratio exceeds the threshold)
    - Minimum sample count
    - Duplicate detection (by filename/hash collision)
    """
    path = _get_dataset_path(request.dataset_name)

    issues: list[ValidationIssue] = []
    checked = 0

    # Gather sample paths
    sample_paths: list[tuple[Path, int]] = []  # (path, label)

    for label_dir, label in [("malware", 1), ("clean", 0), ("goodware", 0)]:
        label_path = path / label_dir
        if label_path.exists():
            for f in label_path.rglob("*"):
                if f.is_file():
                    sample_paths.append((f, label))

    malware_count = sum(1 for _, l in sample_paths if l == 1)
    benign_count = sum(1 for _, l in sample_paths if l == 0)
    total = len(sample_paths)

    # Minimum sample check
    if total < 20:
        issues.append(
            ValidationIssue(
                severity="error",
                message=f"Insufficient samples: {total} (minimum 20 required).",
            )
        )

    if total == 0:
        return ValidateResponse(
            dataset_name=request.dataset_name,
            valid=False,
            issues=issues,
            samples_checked=0,
        )

    # Class balance
    if request.check_balance:
        if benign_count == 0:
            issues.append(
                ValidationIssue(severity="error", message="No benign samples found.")
            )
        elif malware_count == 0:
            issues.append(
                ValidationIssue(severity="error", message="No malware samples found.")
            )
        else:
            ratio = malware_count / benign_count
            if ratio > request.max_imbalance_ratio or (1 / ratio) > request.max_imbalance_ratio:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        message=(
                            f"Class imbalance detected: {malware_count} malware vs "
                            f"{benign_count} benign (ratio {ratio:.2f}, threshold {request.max_imbalance_ratio})."
                        ),
                    )
                )

    # File integrity
    if request.check_integrity:
        corrupt = 0
        seen_hashes: set[str] = set()
        duplicates = 0

        for fpath, _ in sample_paths:
            try:
                with open(fpath, "rb") as f:
                    data = f.read(8192)
                if len(data) == 0:
                    corrupt += 1
                    continue

                h = hashlib.sha256(data).hexdigest()
                if h in seen_hashes:
                    duplicates += 1
                else:
                    seen_hashes.add(h)

                checked += 1
            except (OSError, PermissionError):
                corrupt += 1

        if corrupt > 0:
            issues.append(
                ValidationIssue(
                    severity="error" if corrupt > total * 0.1 else "warning",
                    message=f"{corrupt} sample(s) could not be read or are empty.",
                )
            )

        if duplicates > 0:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    message=f"{duplicates} potential duplicate sample(s) detected (by partial hash).",
                )
            )
    else:
        checked = total

    has_errors = any(i.severity == "error" for i in issues)

    logger.info(
        "Dataset validation complete",
        dataset=request.dataset_name,
        valid=not has_errors,
        issues=len(issues),
        checked=checked,
    )

    return ValidateResponse(
        dataset_name=request.dataset_name,
        valid=not has_errors,
        issues=issues,
        samples_checked=checked,
    )


@router.post("/split", response_model=SplitResponse, dependencies=[Depends(verify_api_key)])
async def create_dataset_split(request: SplitRequest) -> SplitResponse:
    """
    Create train/val/test split assignments for a dataset.

    The split is written to a ``splits.json`` file inside the dataset
    directory.  Each sample's SHA-256 filename stem is mapped to a split
    name ("train", "val", or "test").

    The split can be stratified by label to maintain class proportions in
    each subset.
    """
    import random

    # Validate ratios
    total_ratio = request.train_ratio + request.val_ratio + request.test_ratio
    if abs(total_ratio - 1.0) > 0.01:
        raise HTTPException(
            status_code=422,
            detail=f"Ratios must sum to 1.0, got {total_ratio:.3f}",
        )

    path = _get_dataset_path(request.dataset_name)

    # Gather samples
    samples: list[tuple[str, int]] = []  # (stem, label)

    for label_dir, label in [("malware", 1), ("clean", 0), ("goodware", 0)]:
        label_path = path / label_dir
        if label_path.exists():
            for f in label_path.rglob("*"):
                if f.is_file():
                    samples.append((f.stem, label))

    if len(samples) == 0:
        raise HTTPException(status_code=422, detail="Dataset has no samples to split")

    rng = random.Random(request.seed)

    assignments: dict[str, str] = {}

    if request.stratify:
        # Stratified split: process each label independently
        for label in sorted({l for _, l in samples}):
            label_stems = [s for s, l in samples if l == label]
            rng.shuffle(label_stems)

            n = len(label_stems)
            train_end = int(n * request.train_ratio)
            val_end = train_end + int(n * request.val_ratio)

            for i, stem in enumerate(label_stems):
                if i < train_end:
                    assignments[stem] = "train"
                elif i < val_end:
                    assignments[stem] = "val"
                else:
                    assignments[stem] = "test"
    else:
        all_stems = [s for s, _ in samples]
        rng.shuffle(all_stems)

        n = len(all_stems)
        train_end = int(n * request.train_ratio)
        val_end = train_end + int(n * request.val_ratio)

        for i, stem in enumerate(all_stems):
            if i < train_end:
                assignments[stem] = "train"
            elif i < val_end:
                assignments[stem] = "val"
            else:
                assignments[stem] = "test"

    # Write splits file
    split_file = path / "splits.json"
    split_data = {
        "seed": request.seed,
        "stratified": request.stratify,
        "ratios": {
            "train": request.train_ratio,
            "val": request.val_ratio,
            "test": request.test_ratio,
        },
        "assignments": assignments,
    }
    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)

    counts = Counter(assignments.values())

    logger.info(
        "Dataset split created",
        dataset=request.dataset_name,
        train=counts.get("train", 0),
        val=counts.get("val", 0),
        test=counts.get("test", 0),
    )

    return SplitResponse(
        dataset_name=request.dataset_name,
        splits=dict(counts),
        stratified=request.stratify,
        seed=request.seed,
        split_file=str(split_file),
    )
