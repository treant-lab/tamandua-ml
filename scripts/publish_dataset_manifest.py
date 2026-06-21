#!/usr/bin/env python3
"""
Publish a sanitized ML dataset manifest from an external production dataset.

The production acquisition manifest lives beside raw samples in the isolated
dataset root. This publisher emits a hash-only contract manifest into the repo
so downstream ML benchmarks can consume immutable metadata without copying raw
malware or goodware bytes into Git.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")

SPLIT_MAP = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}


VX_SOURCE_TOKENS = {"vx", "vxug", "vx_underground", "vx-underground", "inthewild", "in_the_wild"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def inside_repo(path: Path) -> bool:
    try:
        path.expanduser().resolve().relative_to(ROOT.resolve())
        return True
    except (OSError, ValueError):
        return False


def normalize_file_type(value: Any) -> str:
    normalized = str(value or "unknown").lower()
    if normalized in {"pe", "elf", "macho", "script", "archive"}:
        return normalized
    return "unknown"


def source_tokens(entry: dict[str, Any]) -> set[str]:
    values: list[Any] = [
        entry.get("source"),
        entry.get("source_id"),
        entry.get("source_type"),
        entry.get("provider"),
        entry.get("dataset"),
    ]
    tags = entry.get("tags")
    if isinstance(tags, list):
        values.extend(tags)
    tokens: set[str] = set()
    for value in values:
        if value is None:
            continue
        normalized = str(value).lower().replace("-", "_")
        tokens.add(normalized)
    return tokens


def sample_source_id(label: str, entry: dict[str, Any]) -> str:
    tokens = source_tokens(entry)
    if label == "malware" and any("virusshare" in token for token in tokens):
        return "virusshare_production"
    if label == "malware":
        return "malwarebazaar_production"
    if label == "goodware":
        return "goodware_system_production"
    return "unknown_production"


def label_source(label: str, entry: dict[str, Any]) -> str:
    tokens = source_tokens(entry)
    if label == "malware" and any("virusshare" in token for token in tokens):
        return "other"
    if label == "malware":
        return "malwarebazaar"
    if label == "goodware":
        return "signed_goodware"
    return "unknown"


def normalize_label(value: Any) -> str:
    label = str(value or "unknown").lower()
    if label == "benign":
        label = "goodware"
    if label not in {"malware", "goodware", "unknown", "suspicious"}:
        return "unknown"
    return label


def normalize_confidence(value: Any, *, default: float) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = default
    return max(0.0, min(1.0, confidence))


def normalize_tags(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def reject_training_holdout_source(entry: dict[str, Any], split_name: str, index: int) -> None:
    source_fields = [
        entry.get("source"),
        entry.get("source_id"),
        entry.get("source_type"),
        entry.get("provider"),
        entry.get("dataset"),
    ]
    normalized = " ".join(str(value).lower() for value in source_fields if value is not None)
    if any(token in normalized for token in VX_SOURCE_TOKENS):
        raise ValueError(
            f"{split_name}[{index}]: vx-underground/InTheWild samples are reserved for holdout benchmarks"
        )


def convert_sample(entry: dict[str, Any], split_name: str, index: int) -> dict[str, Any]:
    reject_training_holdout_source(entry, split_name, index)
    sha256 = str(entry.get("sha256", "")).lower()
    if not SHA256_RE.fullmatch(sha256):
        raise ValueError(f"{split_name}[{index}].sha256: expected 64 hex chars")
    label = normalize_label(entry.get("label"))
    default_confidence = 1.0 if label in {"malware", "goodware"} else 0.0

    return {
        "sample_id": f"{split_name}-{index:06d}-{sha256[:12]}",
        "sha256": sha256,
        "sha1": None,
        "md5": None,
        "label": label,
        "label_source": label_source(label, entry),
        "label_confidence": normalize_confidence(entry.get("detection_rate"), default=default_confidence),
        "family": entry.get("family") if label == "malware" else None,
        "source_id": sample_source_id(label, entry),
        "split": SPLIT_MAP[split_name],
        "file_type": normalize_file_type(entry.get("file_type")),
        "size_bytes": entry.get("file_size"),
        "storage_ref": f"external://tamandua-ml-production/{SPLIT_MAP[split_name]}/{sha256}",
        "raw_malware": label == "malware",
        "tags": normalize_tags(entry.get("tags")),
    }


def validate_publishable_samples(samples: list[dict[str, Any]]) -> None:
    seen_hashes: set[str] = set()
    labels: set[str] = set()
    splits: set[str] = set()
    for index, sample in enumerate(samples):
        sha256 = str(sample["sha256"]).lower()
        if sha256 in seen_hashes:
            raise ValueError(f"samples[{index}].sha256: duplicate sample hash {sha256}")
        seen_hashes.add(sha256)
        label = str(sample["label"])
        labels.add(label)
        if label not in {"malware", "goodware"}:
            raise ValueError(
                f"samples[{index}].label: production candidate training manifests require resolved malware/goodware labels"
            )
        splits.add(str(sample["split"]))

    missing_labels = {"malware", "goodware"} - labels
    if missing_labels:
        raise ValueError(f"samples: missing required production labels: {', '.join(sorted(missing_labels))}")

    missing_splits = {"train", "validation", "test"} - splits
    if missing_splits:
        raise ValueError(f"samples: missing required training splits: {', '.join(sorted(missing_splits))}")


def build_contract_manifest(
    production_manifest: dict[str, Any],
    *,
    source_manifest_path: Path,
    output_path: Path,
    dataset_id: str,
    git_commit: str,
    created_by: str,
) -> dict[str, Any]:
    if inside_repo(source_manifest_path):
        raise ValueError(f"{source_manifest_path}: production manifest must live outside the repository")

    splits = production_manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("production manifest missing object field: splits")

    samples: list[dict[str, Any]] = []
    for split_name, contract_split in SPLIT_MAP.items():
        if split_name == "validation" and "val" in splits:
            continue
        split_entries = splits.get(split_name, [])
        if not isinstance(split_entries, list):
            raise ValueError(f"production manifest split {split_name!r} must be an array")
        for index, entry in enumerate(split_entries):
            if not isinstance(entry, dict):
                raise ValueError(f"{split_name}[{index}]: expected object")
            sample = convert_sample(entry, split_name, index)
            sample["split"] = contract_split
            samples.append(sample)

    if not samples:
        raise ValueError("production manifest contains no samples")
    validate_publishable_samples(samples)

    source_ids = {sample["source_id"] for sample in samples}
    sources = []
    now = datetime.now(timezone.utc).isoformat()
    if "malwarebazaar_production" in source_ids:
        sources.append(
            {
                "source_id": "malwarebazaar_production",
                "source_type": "malwarebazaar",
                "role": "malware",
                "url": "https://bazaar.abuse.ch/",
                "acquisition_command": "apps/tamandua_ml/scripts/download_production_dataset.py",
                "acquired_at": str(production_manifest.get("created_at", now)),
                "operator": created_by,
                "isolated_lab_required": True,
                "notes": "Sanitized hash-only metadata published from external production manifest.",
            }
        )
    if "virusshare_production" in source_ids:
        sources.append(
            {
                "source_id": "virusshare_production",
                "source_type": "virusshare",
                "role": "malware",
                "url": "https://virusshare.com/",
                "acquisition_command": "apps/tamandua_ml/scripts/download_production_dataset.py --use-virusshare-fallback",
                "acquired_at": str(production_manifest.get("created_at", now)),
                "operator": created_by,
                "isolated_lab_required": True,
                "notes": "Sanitized hash-only metadata published from governed VirusShare fallback acquisition.",
            }
        )
    if "goodware_system_production" in source_ids:
        sources.append(
            {
                "source_id": "goodware_system_production",
                "source_type": "goodware_system",
                "role": "goodware",
                "url": None,
                "acquisition_command": "apps/tamandua_ml/scripts/download_production_dataset.py",
                "acquired_at": str(production_manifest.get("created_at", now)),
                "operator": created_by,
                "isolated_lab_required": True,
                "notes": "Sanitized hash-only metadata published from external production manifest.",
            }
        )
    if "unknown_production" in source_ids:
        sources.append(
            {
                "source_id": "unknown_production",
                "source_type": "other",
                "role": "mixed",
                "url": None,
                "acquisition_command": "apps/tamandua_ml/scripts/download_production_dataset.py",
                "acquired_at": str(production_manifest.get("created_at", now)),
                "operator": created_by,
                "isolated_lab_required": True,
                "notes": "Samples with unresolved labels are retained as metadata-only records and must not be used to claim production quality.",
            }
        )

    return {
        "api_version": "tamandua.io/ml-dataset-manifest/v1",
        "kind": "MLDatasetManifest",
        "metadata": {
            "dataset_id": dataset_id,
            "version": "v1",
            "created_at": now,
            "created_by": created_by,
            "purpose": "training",
            "description": "Hash-only production candidate dataset manifest published from external acquisition output.",
            "claim_boundary": "Metadata-only training dataset manifest. Raw samples remain outside Git and production quality still requires ML-1/ML-2/ML-3/ML-4/ML-5/ML-6 evidence.",
            "git_commit": git_commit,
        },
        "storage": {
            "raw_samples_in_git": False,
            "raw_sample_storage": f"external://tamandua-ml-production/{dataset_id}",
            "manifest_path": str(output_path),
            "dvc_remote": None,
            "retention_policy": "Raw samples stay in isolated external malware lab storage.",
        },
        "sources": sources,
        "splits": {
            "strategy": "stratified_family",
            "seed": 42,
            "ratios": {"train": 0.7, "validation": 0.15, "test": 0.15, "holdout": 0.0},
        },
        "samples": samples,
        "quality_gates": {
            "status": "partial",
            "checks": [
                {
                    "name": "raw_samples_not_in_git",
                    "status": "pass",
                    "details": "Published manifest contains hashes and external storage refs only.",
                },
                {
                    "name": "training_quality_not_proven",
                    "status": "warning",
                    "details": "Dataset publication does not prove model quality or production readiness.",
                },
            ],
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish sanitized ML dataset manifest")
    parser.add_argument("--production-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-id", default="ml-prod-candidate-v1")
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--created-by", default="tamandua-ml-dataset-publisher")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = Path(args.production_manifest)
    output_path = Path(args.output)
    manifest = build_contract_manifest(
        load_json(source_path),
        source_manifest_path=source_path,
        output_path=output_path,
        dataset_id=args.dataset_id,
        git_commit=args.git_commit,
        created_by=args.created_by,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"published sanitized dataset manifest: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
