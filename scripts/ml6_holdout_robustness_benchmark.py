#!/usr/bin/env python3
"""
Lane ML-6 cross-time/source holdout robustness benchmark runner.

Consumes a prediction fixture from a governed holdout run and emits
`tamandua.io/ml-benchmark-report/v1`. Use `--dry-run-contract` to validate
report shape without robustness evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MALICIOUS_LABELS = {"malware", "suspicious", "trojan", "ransomware", "spyware", "adware", "worm", "backdoor", "unknown_malware"}
BENIGN_LABELS = {"goodware", "benign"}


@dataclass(frozen=True)
class HoldoutPrediction:
    sample_id: str
    label: str
    source: str
    collection_month: str
    predicted_malicious: bool
    latency_ms: float | None = None

    @property
    def expected_malicious(self) -> bool:
        return self.label in MALICIOUS_LABELS


def load_fixture(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_predictions(fixture: dict[str, Any]) -> list[HoldoutPrediction]:
    predictions: list[HoldoutPrediction] = []
    for item in fixture.get("samples", []):
        label = str(item["label"]).lower()
        if label not in MALICIOUS_LABELS and label not in BENIGN_LABELS:
            label = "unknown_malware" if bool(item.get("expected_malicious", False)) else "benign"
        predictions.append(
            HoldoutPrediction(
                sample_id=str(item["sample_id"]),
                label=label,
                source=str(item.get("source", "unknown")),
                collection_month=str(item.get("collection_month", "unknown")),
                predicted_malicious=bool(item.get("predicted_malicious", False)),
                latency_ms=float(item["latency_ms"]) if item.get("latency_ms") is not None else None,
            )
        )
    return predictions


def compute_metrics(predictions: list[HoldoutPrediction]) -> dict[str, Any]:
    if not predictions:
        return empty_metrics()

    tp = sum(1 for item in predictions if item.expected_malicious and item.predicted_malicious)
    tn = sum(1 for item in predictions if not item.expected_malicious and not item.predicted_malicious)
    fp = sum(1 for item in predictions if not item.expected_malicious and item.predicted_malicious)
    fn = sum(1 for item in predictions if item.expected_malicious and not item.predicted_malicious)
    total = len(predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    latencies = [item.latency_ms for item in predictions if item.latency_ms is not None]

    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "roc_auc": None,
        "verdict_agreement": None,
        "confidence_delta_p95": None,
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "latency_ms_p99": percentile(latencies, 99),
        "throughput_per_second": 1000.0 / statistics.mean(latencies) if latencies else None,
        "memory_mb_peak": None,
        "ml_contribution": {
            "ml_only": tp,
            "ml_assisted": 0,
            "deterministic_only": 0,
            "missed": fn,
        },
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "false_positive_rate": None,
        "false_negative_rate": None,
        "roc_auc": None,
        "verdict_agreement": None,
        "confidence_delta_p95": None,
        "latency_ms_p50": None,
        "latency_ms_p95": None,
        "latency_ms_p99": None,
        "throughput_per_second": None,
        "memory_mb_peak": None,
        "ml_contribution": {
            "ml_only": 0,
            "ml_assisted": 0,
            "deterministic_only": 0,
            "missed": 0,
        },
    }


def robustness_details(predictions: list[HoldoutPrediction]) -> dict[str, Any]:
    return {
        "by_source": group_metrics(predictions, "source"),
        "by_collection_month": group_metrics(predictions, "collection_month"),
        "recall_degradation_earliest_to_latest": recall_degradation(predictions),
    }


def group_metrics(predictions: list[HoldoutPrediction], field: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[HoldoutPrediction]] = {}
    for item in predictions:
        groups.setdefault(getattr(item, field), []).append(item)
    return {name: compact_group_metrics(items) for name, items in sorted(groups.items())}


def compact_group_metrics(predictions: list[HoldoutPrediction]) -> dict[str, Any]:
    metrics = compute_metrics(predictions)
    return {
        "samples": len(predictions),
        "malware": sum(1 for item in predictions if item.expected_malicious),
        "goodware": sum(1 for item in predictions if not item.expected_malicious),
        "recall": metrics["recall"],
        "false_positive_rate": metrics["false_positive_rate"],
        "false_negative_rate": metrics["false_negative_rate"],
    }


def recall_degradation(predictions: list[HoldoutPrediction]) -> float | None:
    by_month = group_metrics(predictions, "collection_month")
    malware_months = [(month, metrics["recall"]) for month, metrics in by_month.items() if metrics["malware"] > 0 and metrics["recall"] is not None]
    if len(malware_months) < 2:
        return None
    earliest = malware_months[0][1]
    latest = malware_months[-1][1]
    return float(earliest - latest)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values_sorted = sorted(values)
    if len(values_sorted) == 1:
        return float(values_sorted[0])
    index = (len(values_sorted) - 1) * q / 100
    lower = int(index)
    upper = min(lower + 1, len(values_sorted) - 1)
    fraction = index - lower
    return float(values_sorted[lower] * (1 - fraction) + values_sorted[upper] * fraction)


def evaluate_quality_gates(
    metrics: dict[str, Any],
    details: dict[str, Any],
    *,
    predictions_count: int,
    min_recall: float | None,
    max_fpr: float | None,
    max_recall_degradation: float | None,
) -> tuple[str, list[dict[str, str]]]:
    if predictions_count == 0:
        return "fail", [{"name": "holdout_predictions", "status": "fail", "details": "No holdout predictions were evaluated."}]

    checks: list[dict[str, str]] = []
    configured = False
    failed = False
    thresholds = [
        ("recall", metrics.get("recall"), min_recall, "min"),
        ("false_positive_rate", metrics.get("false_positive_rate"), max_fpr, "max"),
        ("recall_degradation_earliest_to_latest", details.get("recall_degradation_earliest_to_latest"), max_recall_degradation, "max"),
    ]
    for name, value, threshold, direction in thresholds:
        if threshold is None:
            continue
        configured = True
        passed = value is not None and (value >= threshold if direction == "min" else value <= threshold)
        failed = failed or not passed
        checks.append({"name": f"quality_gate_{name}", "status": "pass" if passed else "fail", "details": f"{name}={value}; threshold {direction} {threshold}."})

    if not configured:
        return "partial", [{"name": "quality_thresholds", "status": "warning", "details": "No ML-6 robustness thresholds were configured; holdout metrics are evidence only."}]
    return ("fail" if failed else "pass"), checks


def build_report(
    *,
    report_id: str,
    git_commit: str,
    command: str,
    fixture_path: Path | None,
    details_path: Path | None,
    fixture: dict[str, Any],
    predictions: list[HoldoutPrediction],
    metrics: dict[str, Any],
    details: dict[str, Any],
    status: str,
    checks: list[dict[str, str]],
    claim_boundary: str,
) -> dict[str, Any]:
    malware_count = sum(1 for item in predictions if item.expected_malicious)
    goodware_count = sum(1 for item in predictions if item.label in BENIGN_LABELS)
    unknown_count = len(predictions) - malware_count - goodware_count
    fixture_ref = str(fixture_path) if fixture_path else "synthetic://tamandua/ml6-holdout-contract"
    artifacts = [{"name": "holdout_prediction_fixture", "path": fixture_ref, "sha256": file_sha256(fixture_path)}]
    if details_path:
        artifacts.append({"name": "holdout_robustness_details", "path": str(details_path), "sha256": file_sha256(details_path) if details_path.exists() else None})

    return {
        "api_version": "tamandua.io/ml-benchmark-report/v1",
        "kind": "MLBenchmarkReport",
        "metadata": {
            "report_id": report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-ml6-holdout-robustness-benchmark",
            "git_commit": git_commit,
            "command": command,
        },
        "lane": "ML-6",
        "subject": {
            "type": "holdout_robustness",
            "name": fixture.get("subject", {}).get("name", "tamandua-ml-holdout-robustness"),
            "version": fixture.get("subject", {}).get("version", "workspace"),
            "artifact_hashes": {},
            "input_contract": {
                "name": "tamandua-holdout-predictions-v1",
                "input_name": "holdout_prediction_fixture",
                "shape": ["prediction-fixture"],
                "preprocessing": "Fixture contains model/platform predictions over governed cross-time/source holdout samples.",
                "threshold": fixture.get("threshold"),
            },
        },
        "dataset": {
            "dataset_id": fixture.get("dataset_id", "ml6-holdout-contract-smoke"),
            "manifest_ref": fixture_ref,
            "sample_counts": {
                "total": len(predictions),
                "malware": malware_count,
                "goodware": goodware_count,
                "unknown": unknown_count,
            },
        },
        "environment": {
            "os": os.name,
            "python_version": sys.version.split()[0],
            "rust_version": fixture.get("environment", {}).get("rust_version"),
            "onnxruntime_version": fixture.get("environment", {}).get("onnxruntime_version"),
            "agent_features": fixture.get("environment", {}).get("agent_features", []),
            "fixture_id": fixture.get("fixture_id"),
            "training_cutoff": fixture.get("training_cutoff"),
            "recall_degradation_earliest_to_latest": details.get("recall_degradation_earliest_to_latest"),
        },
        "metrics": metrics,
        "quality_gate": {
            "status": status,
            "checks": checks,
        },
        "claim_boundary": claim_boundary,
        "artifacts": artifacts,
    }


def file_sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_outputs(report: dict[str, Any], details: dict[str, Any], output: Path, markdown_output: Path | None, details_output: Path | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if details_output:
        details_output.parent.mkdir(parents=True, exist_ok=True)
        details_output.write_text(json.dumps(details, indent=2), encoding="utf-8")
    if markdown_output:
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    return "\n".join(
        [
            "# ML-6 Cross-Time Holdout Robustness Benchmark",
            "",
            f"Report: `{report['metadata']['report_id']}`",
            f"Status: `{report['quality_gate']['status']}`",
            f"Dataset: `{report['dataset']['dataset_id']}`",
            f"Samples: `{report['dataset']['sample_counts']['total']}`",
            "",
            "## Metrics",
            "",
            f"- Recall: `{metrics['recall']}`",
            f"- False positive rate: `{metrics['false_positive_rate']}`",
            f"- False negative rate: `{metrics['false_negative_rate']}`",
            f"- Recall degradation earliest-to-latest: `{report['environment'].get('recall_degradation_earliest_to_latest')}`",
            f"- Latency p95 ms: `{metrics['latency_ms_p95']}`",
            "",
            "## Claim Boundary",
            "",
            report["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lane ML-6 holdout robustness benchmark")
    parser.add_argument("--fixture", default=None, help="Holdout prediction fixture JSON")
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--details-output", default=None)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--quality-gate-min-recall", type=float, default=None)
    parser.add_argument("--quality-gate-max-fpr", type=float, default=None)
    parser.add_argument("--quality-gate-max-recall-degradation", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    details_output = Path(args.details_output) if args.details_output else None
    if args.dry_run_contract:
        fixture: dict[str, Any] = {"fixture_id": "ml6-holdout-contract-dry-run", "dataset_id": "ml6-holdout-contract-smoke", "samples": []}
        fixture_path = None
        predictions: list[HoldoutPrediction] = []
        metrics = empty_metrics()
        details = robustness_details(predictions)
        status = "not_run"
        checks = [{"name": "holdout_predictions", "status": "not_run", "details": "Dry-run contract mode does not evaluate holdout predictions."}]
        claim_boundary = "ML-6 contract dry run only. Does not benchmark robustness, drift, or cross-time detection."
    else:
        if not args.fixture:
            raise SystemExit("--fixture is required unless --dry-run-contract is set")
        fixture_path = Path(args.fixture)
        fixture = load_fixture(fixture_path)
        predictions = parse_predictions(fixture)
        metrics = compute_metrics(predictions)
        details = robustness_details(predictions)
        status, checks = evaluate_quality_gates(
            metrics,
            details,
            predictions_count=len(predictions),
            min_recall=args.quality_gate_min_recall,
            max_fpr=args.quality_gate_max_fpr,
            max_recall_degradation=args.quality_gate_max_recall_degradation,
        )
        claim_boundary = (
            "ML-6 holdout robustness benchmark. Supports cross-time/source robustness claims only for the governed "
            "holdout fixture, training cutoff, model/platform build, and sources recorded by the report."
        )

    report = build_report(
        report_id=args.report_id,
        git_commit=args.git_commit,
        command=" ".join(sys.argv),
        fixture_path=fixture_path,
        details_path=details_output,
        fixture=fixture,
        predictions=predictions,
        metrics=metrics,
        details=details,
        status=status,
        checks=checks,
        claim_boundary=claim_boundary,
    )
    write_outputs(report, details, Path(args.output), Path(args.markdown_output) if args.markdown_output else None, details_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
