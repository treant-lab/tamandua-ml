#!/usr/bin/env python3
"""
Build metadata-only ML-5 replay or ML-6 holdout outcome artifacts.

The input may be a JSON object with samples[], a raw JSON array, or JSONL. It
must contain verdict/prediction metadata only; raw binary fields are rejected by
the contract validator before the output is written.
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

from validate_ml_contracts import (  # noqa: E402
    ContractError,
    validate_ml5_replay_outcomes,
    validate_ml6_holdout_prediction_outcomes,
)


MALICIOUS_LABELS = {
    "malware",
    "suspicious",
    "trojan",
    "ransomware",
    "spyware",
    "adware",
    "worm",
    "backdoor",
    "unknown_malware",
}
BENIGN_LABELS = {"goodware", "benign"}
PLACEHOLDER_PREFIXES = ("replace-with-", "<")


def load_payload(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{path}: empty input")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def load_samples(path: Path) -> list[dict[str, Any]]:
    payload = load_payload(path)
    if isinstance(payload, list):
        samples = payload
    elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        samples = payload["samples"]
    else:
        raise ValueError(f"{path}: expected a JSON array, JSONL rows, or an object with samples[]")
    if not samples:
        raise ValueError(f"{path}: samples[] must be nonempty")
    return [normalize_input_sample(item, index) for index, item in enumerate(samples)]


def normalize_label(item: dict[str, Any]) -> str:
    raw_label = item.get("label")
    if raw_label is None:
        raw_label = "unknown_malware" if bool(item.get("expected_malicious", False)) else "benign"
    label = str(raw_label).lower()
    if label in MALICIOUS_LABELS or label in BENIGN_LABELS:
        return label
    return "unknown_malware" if bool(item.get("expected_malicious", False)) else "benign"


def normalize_input_sample(item: Any, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"samples[{index}]: expected object")
    sample = dict(item)
    sample["sample_id"] = str(sample.get("sample_id") or sample.get("sha256") or f"sample-{index + 1:04d}")
    sample["label"] = normalize_label(sample)
    sample["expected_malicious"] = bool(sample.get("expected_malicious", sample["label"] in MALICIOUS_LABELS))
    return sample


def optional_fields(source: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: source[name] for name in names if name in source}


def require_ref(value: str | None, name: str) -> str:
    if value is None or not str(value).strip() or str(value).strip().startswith("<"):
        raise ValueError(f"--{name} is required and must not be a placeholder")
    return str(value)


def reject_placeholder(value: str, field: str) -> None:
    lowered = value.lower()
    if any(lowered.startswith(prefix) for prefix in PLACEHOLDER_PREFIXES) or "replace-with" in lowered:
        raise ValueError(f"{field}: placeholder values are not valid executed outcomes")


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
    source_ids = sorted({str(sample.get("source") or sample.get("source_id") or "unknown-holdout") for sample in samples}.union(explicit_sources))
    sources: list[dict[str, Any]] = []
    for source_id in source_ids:
        source_type = infer_source_type(source_id)
        sources.append(
            {
                "source_id": source_id,
                "source_type": source_type,
                "role": "holdout_candidate" if source_type == "vx_underground" else "holdout",
                "used_in_training": False,
                "claim_boundary": "Metadata-only holdout source; raw samples are excluded.",
            }
        )
    return sources


def build_ml5(args: argparse.Namespace) -> dict[str, Any]:
    samples = []
    for item in load_samples(Path(args.input)):
        reject_placeholder(item["sample_id"], "sample_id")
        if "trace_id" in item:
            reject_placeholder(str(item["trace_id"]), "trace_id")
        sample = {
            "sample_id": item["sample_id"],
            "label": item["label"],
            "expected_malicious": item["expected_malicious"],
            "deterministic_detected": bool(item.get("deterministic_detected", item.get("deterministic_verdict", False))),
            "ml_detected": bool(item.get("ml_detected", item.get("ml_verdict", item.get("predicted_malicious", False)))),
        }
        sample.update(optional_fields(item, ("latency_ms", "alert_created", "duplicate_suppressed", "trace_id")))
        samples.append(sample)
    return {
        "api_version": "tamandua.io/ml5-replay-outcomes/v1",
        "kind": "ML5ReplayOutcomes",
        "dataset_id": args.dataset_id,
        "produced_at": args.produced_at,
        "created_by": "tamandua-ml-build-ml-replay-holdout-outcomes",
        "raw_samples_in_artifact": False,
        "pipeline_trace_ref": require_ref(args.pipeline_trace_ref, "pipeline-trace-ref"),
        "model_report_ref": require_ref(args.model_report_ref, "model-report-ref"),
        "ml_service_report_ref": require_ref(args.ml_service_report_ref, "ml-service-report-ref"),
        "agent_parity_report_ref": require_ref(args.agent_parity_report_ref, "agent-parity-report-ref"),
        "samples": samples,
        "claim_boundary": "Metadata-only ML-5 replay outcomes; raw samples are excluded from this artifact.",
    }


def build_ml6(args: argparse.Namespace) -> dict[str, Any]:
    loaded = load_samples(Path(args.input))
    samples = []
    for item in loaded:
        reject_placeholder(item["sample_id"], "sample_id")
        collection_month = str(item.get("collection_month", ""))
        if not collection_month:
            raise ValueError(f"{item['sample_id']}: collection_month is required for ML-6 outcomes")
        sample = {
            "sample_id": item["sample_id"],
            "label": item["label"],
            "expected_malicious": item["expected_malicious"],
            "source": str(item.get("source") or item.get("source_id") or "unknown-holdout"),
            "collection_month": collection_month,
            "predicted_malicious": bool(item.get("predicted_malicious", item.get("ml_detected", False))),
        }
        reject_placeholder(sample["source"], "source")
        sample.update(optional_fields(item, ("latency_ms",)))
        samples.append(sample)
    return {
        "api_version": "tamandua.io/ml6-holdout-prediction-outcomes/v1",
        "kind": "ML6HoldoutPredictionOutcomes",
        "dataset_id": args.dataset_id,
        "produced_at": args.produced_at,
        "created_by": "tamandua-ml-build-ml-replay-holdout-outcomes",
        "training_cutoff": args.training_cutoff,
        "raw_samples_in_artifact": False,
        "model_report_ref": require_ref(args.model_report_ref, "model-report-ref"),
        "holdout_sources": build_holdout_sources(loaded, args.holdout_source),
        "samples": samples,
        "claim_boundary": "Metadata-only ML-6 holdout prediction outcomes; raw samples are excluded from this artifact.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["ml5", "ml6"], required=True)
    parser.add_argument("--input", required=True, help="JSON/JSONL metadata results with samples")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-id", default="ml-prod-candidate-v1")
    parser.add_argument("--produced-at", default=datetime.now(timezone.utc).isoformat())
    parser.add_argument("--model-report-ref", default=None)
    parser.add_argument("--ml-service-report-ref", default=None)
    parser.add_argument("--agent-parity-report-ref", default=None)
    parser.add_argument("--pipeline-trace-ref", default=None)
    parser.add_argument("--training-cutoff", default=None)
    parser.add_argument("--holdout-source", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    try:
        if args.kind == "ml5":
            artifact = build_ml5(args)
            validate_ml5_replay_outcomes(artifact, output)
        else:
            if not args.training_cutoff:
                raise ValueError("--training-cutoff is required for --kind ml6")
            artifact = build_ml6(args)
            validate_ml6_holdout_prediction_outcomes(artifact, output)
    except (ContractError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"wrote {args.kind.upper()} outcome artifact: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
