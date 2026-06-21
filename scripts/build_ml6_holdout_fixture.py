#!/usr/bin/env python3
"""
Build a schema-valid ML-6 cross-time holdout prediction fixture.

The input is a JSON object with a `samples` array, or a raw JSON array of
prediction objects. The fixture stores prediction metadata only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import ContractError, validate_ml6_holdout_fixture


MALICIOUS_LABELS = {"malware", "suspicious", "trojan", "ransomware", "spyware", "adware", "worm", "backdoor", "unknown_malware"}
BENIGN_LABELS = {"goodware", "benign"}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_samples(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    if isinstance(payload, list):
        samples = payload
    elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        samples = payload["samples"]
    else:
        raise ValueError(f"{path}: expected a JSON array or an object with samples[]")
    return [normalize_sample(item, index) for index, item in enumerate(samples)]


def normalize_sample(item: Any, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"samples[{index}]: expected object")

    label = str(item.get("label", "unknown_malware" if item.get("expected_malicious") else "benign")).lower()
    if label not in MALICIOUS_LABELS and label not in BENIGN_LABELS:
        label = "unknown_malware" if bool(item.get("expected_malicious", False)) else "benign"

    sample = {
        "sample_id": str(item.get("sample_id") or item.get("sha256") or f"sample-{index + 1:04d}"),
        "label": label,
        "expected_malicious": bool(item.get("expected_malicious", label in MALICIOUS_LABELS)),
        "source": str(item.get("source") or item.get("source_id") or "unknown-holdout"),
        "collection_month": str(item.get("collection_month")),
        "predicted_malicious": bool(item.get("predicted_malicious", item.get("ml_detected", False))),
    }
    if sample["collection_month"] in {"None", ""}:
        raise ValueError(f"samples[{index}].collection_month: required in YYYY-MM format")
    if "latency_ms" in item:
        sample["latency_ms"] = item["latency_ms"]
    return sample


def infer_source_type(source_id: str) -> str:
    lowered = source_id.lower()
    if "vx" in lowered or "inthewild" in lowered:
        return "vx_underground"
    if "virusshare" in lowered:
        return "virusshare"
    if "goodware" in lowered:
        return "goodware_system"
    if "virustotal" in lowered or lowered.startswith("vt"):
        return "virustotal"
    if "hybrid" in lowered:
        return "hybrid_analysis"
    if "malwarebazaar" in lowered or lowered.startswith("mb"):
        return "malwarebazaar"
    return "other"


def build_holdout_sources(samples: list[dict[str, Any]], explicit_sources: list[str]) -> list[dict[str, Any]]:
    source_ids = sorted({str(sample["source"]) for sample in samples}.union(explicit_sources))
    sources: list[dict[str, Any]] = []
    for source_id in source_ids:
        source_type = infer_source_type(source_id)
        role = "holdout_candidate" if source_type == "vx_underground" else "holdout"
        sources.append(
            {
                "source_id": source_id,
                "source_type": source_type,
                "role": role,
                "used_in_training": False,
                "claim_boundary": "Holdout prediction metadata only; raw samples are not copied into this fixture.",
            }
        )
    return sources


def build_fixture(args: argparse.Namespace) -> dict[str, Any]:
    samples = load_samples(Path(args.samples))
    return {
        "api_version": "tamandua.io/ml6-holdout-prediction-fixture/v1",
        "kind": "ML6HoldoutPredictionFixture",
        "fixture_id": args.fixture_id,
        "dataset_id": args.dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": "tamandua-ml-build-ml6-holdout-fixture",
        "training_cutoff": args.training_cutoff,
        "raw_samples_in_fixture": False,
        "model_report_ref": args.model_report_ref,
        "subject": {
            "name": args.subject_name,
            "version": args.subject_version,
            "build_ref": args.build_ref,
        },
        "environment": {
            "agent_features": args.agent_feature,
            "rust_version": args.rust_version,
            "onnxruntime_version": args.onnxruntime_version,
        },
        "holdout_sources": build_holdout_sources(samples, args.holdout_source),
        "samples": samples,
        "claim_boundary": (
            "ML-6 holdout prediction fixture only. Contains prediction metadata, "
            "does not copy raw samples, and does not support zero-day claims by itself."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, help="JSON array or object with samples[]")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixture-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--training-cutoff", required=True, help="ISO-8601 cutoff timestamp")
    parser.add_argument("--subject-name", default="tamandua-ml-holdout-robustness")
    parser.add_argument("--subject-version", default="workspace")
    parser.add_argument("--build-ref", default="workspace")
    parser.add_argument("--model-report-ref", default=None)
    parser.add_argument("--holdout-source", action="append", default=[])
    parser.add_argument("--agent-feature", action="append", default=["onnx", "ml-local"])
    parser.add_argument("--rust-version", default=None)
    parser.add_argument("--onnxruntime-version", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fixture = build_fixture(args)
    output = Path(args.output)
    try:
        validate_ml6_holdout_fixture(fixture, output)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"wrote ML-6 holdout fixture: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
