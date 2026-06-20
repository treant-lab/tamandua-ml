#!/usr/bin/env python3
"""
Offline goodware dataset quality report.

This script does not acquire samples or call external services. It inspects an
existing dataset manifest, and optionally local benign files, to report:
- duplicate SHA256 values
- hashes present in more than one split
- goodware split/source coverage
- local goodware byte hash mismatches when --dataset-root is provided
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")
SPLIT_ALIASES = {
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "train": "train",
    "test": "test",
    "holdout": "holdout",
    "smoke": "smoke",
}


@dataclass(frozen=True)
class ManifestSample:
    sha256: str
    label: str
    split: str
    source_id: str
    size_bytes: int | None
    storage_ref: str | None


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def normalize_split(value: Any) -> str:
    raw = str(value or "unknown").lower()
    return SPLIT_ALIASES.get(raw, raw)


def normalize_label(value: Any) -> str:
    raw = str(value or "unknown").lower()
    if raw == "benign":
        return "goodware"
    return raw


def normalize_size(value: Any) -> int | None:
    if value is None:
        return None
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return size if size >= 0 else None


def samples_from_contract_manifest(manifest: dict[str, Any]) -> list[ManifestSample]:
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        return []

    normalized: list[ManifestSample] = []
    for index, entry in enumerate(samples):
        if not isinstance(entry, dict):
            continue
        normalized.append(
            ManifestSample(
                sha256=str(entry.get("sha256", "")).lower(),
                label=normalize_label(entry.get("label")),
                split=normalize_split(entry.get("split")),
                source_id=str(entry.get("source_id") or "unknown"),
                size_bytes=normalize_size(entry.get("size_bytes")),
                storage_ref=str(entry["storage_ref"]) if entry.get("storage_ref") is not None else None,
            )
        )
    return normalized


def samples_from_split_manifest(manifest: dict[str, Any]) -> list[ManifestSample]:
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        return []

    normalized: list[ManifestSample] = []
    for split_name, entries in splits.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            label = normalize_label(entry.get("label"))
            source_id = str(entry.get("source_id") or entry.get("source") or "unknown")
            normalized.append(
                ManifestSample(
                    sha256=str(entry.get("sha256", "")).lower(),
                    label=label,
                    split=normalize_split(split_name),
                    source_id=source_id,
                    size_bytes=normalize_size(entry.get("file_size", entry.get("size_bytes"))),
                    storage_ref=str(entry["storage_ref"]) if entry.get("storage_ref") is not None else None,
                )
            )
    return normalized


def load_manifest_samples(manifest_path: Path) -> list[ManifestSample]:
    manifest = load_json(manifest_path)
    samples = samples_from_contract_manifest(manifest)
    if samples:
        return samples
    samples = samples_from_split_manifest(manifest)
    if samples:
        return samples
    raise ValueError(f"{manifest_path}: no samples found in contract samples[] or splits object")


def candidate_goodware_paths(dataset_root: Path, sample: ManifestSample) -> list[Path]:
    filenames = [f"{sample.sha256}.bin", sample.sha256]
    split_dirs = [sample.split]
    if sample.split == "validation":
        split_dirs.append("val")

    candidates: list[Path] = []
    for directory in ["goodware", *split_dirs]:
        for filename in filenames:
            candidates.append(dataset_root / directory / filename)
    return candidates


def find_existing_goodware_path(dataset_root: Path, sample: ManifestSample) -> Path | None:
    for candidate in candidate_goodware_paths(dataset_root, sample):
        if candidate.is_file():
            return candidate
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_quality_report(
    manifest_path: Path,
    *,
    dataset_root: Path | None = None,
) -> dict[str, Any]:
    samples = load_manifest_samples(manifest_path)
    goodware = [sample for sample in samples if sample.label == "goodware"]

    issues: list[dict[str, Any]] = []
    by_hash: dict[str, list[ManifestSample]] = defaultdict(list)
    split_hashes: dict[str, set[str]] = defaultdict(set)
    label_counts = Counter(sample.label for sample in samples)
    goodware_by_split = Counter(sample.split for sample in goodware)
    goodware_by_source = Counter(sample.source_id for sample in goodware)

    for sample in samples:
        if not SHA256_RE.fullmatch(sample.sha256):
            issues.append(
                {
                    "severity": "error",
                    "category": "hash_format",
                    "sha256": sample.sha256,
                    "split": sample.split,
                    "message": "Sample SHA256 is not 64 hex characters.",
                }
            )
            continue
        by_hash[sample.sha256].append(sample)
        split_hashes[sample.split].add(sample.sha256)

    for sha256, entries in sorted(by_hash.items()):
        if len(entries) > 1:
            issues.append(
                {
                    "severity": "error",
                    "category": "duplicate_hash",
                    "sha256": sha256,
                    "splits": sorted({entry.split for entry in entries}),
                    "labels": sorted({entry.label for entry in entries}),
                    "count": len(entries),
                    "message": "Manifest contains the same SHA256 more than once.",
                }
            )

    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    for split_name, hashes in split_hashes.items():
        for sha256 in hashes:
            hash_to_splits[sha256].add(split_name)
    for sha256, splits in sorted(hash_to_splits.items()):
        if len(splits) > 1:
            issues.append(
                {
                    "severity": "error",
                    "category": "split_leakage",
                    "sha256": sha256,
                    "splits": sorted(splits),
                    "message": "Sample SHA256 appears in more than one split.",
                }
            )

    local_goodware_checked = 0
    local_goodware_missing = 0
    if dataset_root is not None:
        for sample in goodware:
            if not SHA256_RE.fullmatch(sample.sha256):
                continue
            local_path = find_existing_goodware_path(dataset_root, sample)
            if local_path is None:
                local_goodware_missing += 1
                continue
            local_goodware_checked += 1
            actual_sha256 = sha256_file(local_path)
            if actual_sha256 != sample.sha256:
                issues.append(
                    {
                        "severity": "error",
                        "category": "local_hash_mismatch",
                        "sha256": sample.sha256,
                        "actual_sha256": actual_sha256,
                        "path": str(local_path),
                        "split": sample.split,
                        "message": "Local goodware file bytes do not match manifest SHA256.",
                    }
                )
            if sample.size_bytes is not None and local_path.stat().st_size != sample.size_bytes:
                issues.append(
                    {
                        "severity": "warning",
                        "category": "local_size_mismatch",
                        "sha256": sample.sha256,
                        "expected_size_bytes": sample.size_bytes,
                        "actual_size_bytes": local_path.stat().st_size,
                        "path": str(local_path),
                        "split": sample.split,
                        "message": "Local goodware file size does not match manifest metadata.",
                    }
                )

    issue_counts = Counter(issue["severity"] for issue in issues)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "claim_boundary": "Offline manifest/local-file quality check only. No sample acquisition, network calls, credential use, or production detection claim.",
        "manifest_path": str(manifest_path),
        "dataset_root": str(dataset_root) if dataset_root is not None else None,
        "passed": issue_counts.get("error", 0) == 0,
        "summary": {
            "total_samples": len(samples),
            "unique_hashes": len(by_hash),
            "duplicate_hash_entries": sum(max(0, len(entries) - 1) for entries in by_hash.values()),
            "labels": dict(sorted(label_counts.items())),
            "goodware_samples": len(goodware),
            "goodware_by_split": dict(sorted(goodware_by_split.items())),
            "goodware_by_source": dict(sorted(goodware_by_source.items())),
            "local_goodware_checked": local_goodware_checked,
            "local_goodware_missing": local_goodware_missing,
        },
        "issue_summary": {
            "errors": issue_counts.get("error", 0),
            "warnings": issue_counts.get("warning", 0),
        },
        "issues": issues,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an offline goodware dataset quality report")
    parser.add_argument("--manifest", required=True, help="Path to dataset manifest JSON")
    parser.add_argument("--dataset-root", help="Optional local dataset root for goodware byte hash checks")
    parser.add_argument("--output", help="Optional output JSON path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_quality_report(
        Path(args.manifest),
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
