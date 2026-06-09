#!/usr/bin/env python3
"""
Generate a Tamandua ML model card from governed benchmark artifacts.

The model card is intentionally evidence-driven: it summarizes the benchmark
report, dataset manifest, and optional model contract without upgrading claim
language beyond the recorded quality gates.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PRODUCTION_READY_STATUSES = {"pass"}
PRODUCTION_CANDIDATE_DATASET_ID = "ml-prod-candidate-v1"
PRODUCTION_CANDIDATE_REPORT_ID = "ml_prod_candidate_v1_ml1"
PRODUCTION_CANDIDATE_MANIFEST_REF = "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def production_readiness(report: dict[str, Any], manifest: dict[str, Any], contract: dict[str, Any] | None) -> tuple[str, list[str]]:
    reasons: list[str] = []
    report_status = report.get("quality_gate", {}).get("status")
    manifest_purpose = manifest.get("metadata", {}).get("purpose")
    manifest_boundary = manifest.get("metadata", {}).get("claim_boundary")
    contract_status = contract.get("quality_gates", {}).get("status") if contract else None
    report_metadata = report.get("metadata", {})
    report_dataset = report.get("dataset", {})
    report_subject = report.get("subject", {})
    manifest_metadata = manifest.get("metadata", {})
    sample_counts = report_dataset.get("sample_counts", {})

    if report_status not in PRODUCTION_READY_STATUSES:
        reasons.append(f"benchmark quality gate is `{report_status}`")
    if report.get("lane") != "ML-1":
        reasons.append(f"benchmark lane is `{report.get('lane')}`")
    if report_metadata.get("report_id") != PRODUCTION_CANDIDATE_REPORT_ID:
        reasons.append(f"benchmark report_id is `{report_metadata.get('report_id')}`")
    if report_subject.get("version") != PRODUCTION_CANDIDATE_DATASET_ID:
        reasons.append(f"model version is `{report_subject.get('version')}`")
    if report_dataset.get("dataset_id") != PRODUCTION_CANDIDATE_DATASET_ID:
        reasons.append(f"benchmark dataset_id is `{report_dataset.get('dataset_id')}`")
    if not str(report_dataset.get("manifest_ref", "")).endswith(PRODUCTION_CANDIDATE_MANIFEST_REF):
        reasons.append("benchmark manifest_ref is not the production candidate manifest")
    if manifest_metadata.get("dataset_id") != PRODUCTION_CANDIDATE_DATASET_ID:
        reasons.append(f"manifest dataset_id is `{manifest_metadata.get('dataset_id')}`")
    if manifest_purpose in {"smoke", "parity"}:
        reasons.append(f"dataset purpose is `{manifest_purpose}`")
    if manifest_purpose != "training":
        reasons.append(f"dataset purpose is not `training`")
    if int(sample_counts.get("malware") or 0) <= 0 or int(sample_counts.get("goodware") or 0) <= 0:
        reasons.append("benchmark must include malware and goodware samples")
    if manifest_boundary:
        boundary_lower = str(manifest_boundary).lower()
        if "not valid for production" in boundary_lower or "shape" in boundary_lower:
            reasons.append("dataset claim boundary excludes production detection claims")
    if contract is not None and contract_status not in PRODUCTION_READY_STATUSES:
        reasons.append(f"model contract quality gate is `{contract_status}`")

    if reasons:
        return "not_production_ready", reasons
    return "production_candidate", ["all supplied evidence gates are pass"]


def metric_value(metrics: dict[str, Any], name: str) -> str:
    value = metrics.get(name)
    if value is None:
        return "not recorded"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_model_card(
    *,
    report: dict[str, Any],
    manifest: dict[str, Any],
    contract: dict[str, Any] | None,
    benchmark_path: Path,
    manifest_path: Path,
    contract_path: Path | None,
) -> str:
    readiness, readiness_reasons = production_readiness(report, manifest, contract)
    metrics = report.get("metrics", {})
    subject = report.get("subject", {})
    dataset = report.get("dataset", {})
    model_contract = contract.get("model", {}) if contract else {}
    labels = model_contract.get("labels") or subject.get("input_contract", {}).get("labels") or []

    lines = [
        f"# Model Card: {subject.get('name', 'unknown-model')}",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"Readiness: `{readiness}`",
        "",
        "## Summary",
        "",
        f"- Model/version: `{subject.get('name', 'unknown')}` / `{subject.get('version', 'unknown')}`",
        f"- Benchmark lane: `{report.get('lane', 'unknown')}`",
        f"- Benchmark report: `{benchmark_path}`",
        f"- Dataset manifest: `{manifest_path}`",
        f"- Model contract: `{contract_path if contract_path else 'not supplied'}`",
        f"- Dataset: `{dataset.get('dataset_id', manifest.get('metadata', {}).get('dataset_id', 'unknown'))}`",
        f"- Dataset purpose: `{manifest.get('metadata', {}).get('purpose', 'unknown')}`",
        "",
        "## Intended Use",
        "",
        claim_boundary_sentence(report, manifest, contract),
        "",
        "## Architecture And Contract",
        "",
        f"- Subject type: `{subject.get('type', 'unknown')}`",
        f"- Architecture: `{model_contract.get('architecture', 'not supplied')}`",
        f"- Input contract: `{subject.get('input_contract', {}).get('name', 'not supplied')}`",
        f"- Input shape: `{subject.get('input_contract', {}).get('shape', 'not supplied')}`",
        f"- Threshold: `{subject.get('input_contract', {}).get('threshold', 'not supplied')}`",
        f"- Labels: `{', '.join(labels) if labels else 'not supplied'}`",
        "",
        "## Dataset",
        "",
        f"- Total samples: `{dataset.get('sample_counts', {}).get('total', 0)}`",
        f"- Malware samples: `{dataset.get('sample_counts', {}).get('malware', 0)}`",
        f"- Goodware samples: `{dataset.get('sample_counts', {}).get('goodware', 0)}`",
        f"- Unknown samples: `{dataset.get('sample_counts', {}).get('unknown', 0)}`",
        f"- Raw samples in Git: `{manifest.get('storage', {}).get('raw_samples_in_git', 'unknown')}`",
        f"- Storage: `{manifest.get('storage', {}).get('raw_sample_storage', 'unknown')}`",
        "",
        "## Evaluation",
        "",
        f"- Quality gate: `{report.get('quality_gate', {}).get('status', 'unknown')}`",
        f"- Accuracy: `{metric_value(metrics, 'accuracy')}`",
        f"- Precision: `{metric_value(metrics, 'precision')}`",
        f"- Recall: `{metric_value(metrics, 'recall')}`",
        f"- F1: `{metric_value(metrics, 'f1')}`",
        f"- False positive rate: `{metric_value(metrics, 'false_positive_rate')}`",
        f"- False negative rate: `{metric_value(metrics, 'false_negative_rate')}`",
        f"- Latency p95 ms: `{metric_value(metrics, 'latency_ms_p95')}`",
        "",
        "## Readiness Decision",
        "",
    ]
    lines.extend(f"- {reason}." for reason in readiness_reasons)
    lines.extend(
        [
            "",
            "## Evidence Checks",
            "",
        ]
    )
    lines.extend(render_checks(report.get("quality_gate", {}).get("checks", [])))
    if contract:
        lines.extend(["", "## Contract Checks", ""])
        lines.extend(render_checks(contract.get("quality_gates", {}).get("checks", [])))
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            report.get("claim_boundary", "No benchmark claim boundary supplied."),
            "",
            manifest.get("metadata", {}).get("claim_boundary", "No dataset claim boundary supplied."),
            "",
        ]
    )
    return "\n".join(lines)


def claim_boundary_sentence(report: dict[str, Any], manifest: dict[str, Any], contract: dict[str, Any] | None) -> str:
    readiness, _ = production_readiness(report, manifest, contract)
    if readiness != "production_candidate":
        return "This model card records evidence only. It does not authorize production detection, blocking, or product-quality claims."
    return "This model card supports production-candidate review within the supplied benchmark, dataset, and model-contract boundaries."


def render_checks(checks: list[dict[str, Any]]) -> list[str]:
    if not checks:
        return ["- No checks recorded."]
    return [
        f"- `{check.get('name', 'unknown')}`: `{check.get('status', 'unknown')}`"
        + (f" - {check.get('details') or check.get('notes')}" if check.get("details") or check.get("notes") else "")
        for check in checks
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Tamandua ML model card")
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--model-contract", default=None)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    benchmark_path = Path(args.benchmark_report)
    manifest_path = Path(args.dataset_manifest)
    contract_path = Path(args.model_contract) if args.model_contract else None
    report = load_json(benchmark_path)
    manifest = load_json(manifest_path)
    contract = load_json(contract_path) if contract_path else None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_model_card(
            report=report,
            manifest=manifest,
            contract=contract,
            benchmark_path=benchmark_path,
            manifest_path=manifest_path,
            contract_path=contract_path,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
