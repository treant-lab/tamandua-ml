#!/usr/bin/env python3
"""
Build a schema-valid ML-5 full-pipeline replay fixture.

The input is a JSON object with a `samples` array, or a raw JSON array of sample
objects. Samples must contain verdict outcomes, not raw binaries.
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

from validate_ml_contracts import ContractError, validate_ml5_pipeline_fixture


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

    expected_malicious = bool(item.get("expected_malicious", label in MALICIOUS_LABELS))
    sample = {
        "sample_id": str(item.get("sample_id") or item.get("sha256") or f"sample-{index + 1:04d}"),
        "label": label,
        "expected_malicious": expected_malicious,
        "deterministic_detected": bool(item.get("deterministic_detected", item.get("deterministic_verdict", False))),
        "ml_detected": bool(item.get("ml_detected", item.get("ml_verdict", False))),
    }
    for key in ("latency_ms", "alert_created", "duplicate_suppressed", "trace_id"):
        if key in item:
            sample[key] = item[key]
    return sample


def build_fixture(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(Path(args.evidence)) if args.evidence else {}
    if not isinstance(evidence, dict):
        raise ValueError("--evidence must point to a JSON object")

    return {
        "api_version": "tamandua.io/ml5-pipeline-fixture/v1",
        "kind": "ML5PipelineReplayFixture",
        "fixture_id": args.fixture_id,
        "dataset_id": args.dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": "tamandua-ml-build-ml5-pipeline-fixture",
        "raw_samples_in_fixture": False,
        "pipeline_trace_ref": args.pipeline_trace_ref,
        "model_report_ref": args.model_report_ref or evidence.get("model_report_ref"),
        "ml_service_report_ref": args.ml_service_report_ref or evidence.get("ml_service_report_ref"),
        "agent_parity_report_ref": args.agent_parity_report_ref or evidence.get("agent_parity_report_ref"),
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
        "samples": load_samples(Path(args.samples)),
        "claim_boundary": (
            "ML-5 replay fixture only. Contains verdict metadata and trace references, "
            "does not copy raw malware samples, and does not prove production impact by itself."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, help="JSON array or object with samples[]")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixture-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--subject-name", default="tamandua-full-detection-pipeline")
    parser.add_argument("--subject-version", default="workspace")
    parser.add_argument("--build-ref", default="workspace")
    parser.add_argument("--pipeline-trace-ref", default=None)
    parser.add_argument("--model-report-ref", default=None)
    parser.add_argument("--ml-service-report-ref", default=None)
    parser.add_argument("--agent-parity-report-ref", default=None)
    parser.add_argument("--evidence", default=None, help="Optional metadata object with report refs")
    parser.add_argument("--agent-feature", action="append", default=["onnx", "ml-local"])
    parser.add_argument("--rust-version", default=None)
    parser.add_argument("--onnxruntime-version", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fixture = build_fixture(args)
    output = Path(args.output)
    try:
        validate_ml5_pipeline_fixture(fixture, output)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"wrote ML-5 pipeline fixture: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
