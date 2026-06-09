#!/usr/bin/env python3
"""
Lane ML-5 full Tamandua pipeline benchmark runner.

Consumes replay fixture output that compares deterministic Tamandua detections
with ML detections and emits `tamandua.io/ml-benchmark-report/v1`.

Use `--dry-run-contract` to validate report shape without replay evidence.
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
class PipelineSample:
    sample_id: str
    label: str
    deterministic_detected: bool
    ml_detected: bool
    latency_ms: float | None = None
    alert_created: bool | None = None
    duplicate_suppressed: bool | None = None
    trace_id: str | None = None

    @property
    def expected_malicious(self) -> bool:
        return self.label in MALICIOUS_LABELS

    @property
    def final_detected(self) -> bool:
        return self.deterministic_detected or self.ml_detected


def load_fixture(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_samples(fixture: dict[str, Any]) -> list[PipelineSample]:
    samples: list[PipelineSample] = []
    for item in fixture.get("samples", []):
        label = str(item["label"]).lower()
        if label not in MALICIOUS_LABELS and label not in BENIGN_LABELS:
            label = "unknown_malware" if bool(item.get("expected_malicious", False)) else "benign"
        samples.append(
            PipelineSample(
                sample_id=str(item["sample_id"]),
                label=label,
                deterministic_detected=bool(item.get("deterministic_detected", False)),
                ml_detected=bool(item.get("ml_detected", False)),
                latency_ms=optional_float(item.get("latency_ms")),
                alert_created=optional_bool(item.get("alert_created")),
                duplicate_suppressed=optional_bool(item.get("duplicate_suppressed")),
                trace_id=item.get("trace_id"),
            )
        )
    return samples


def optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def compute_metrics(samples: list[PipelineSample]) -> dict[str, Any]:
    if not samples:
        return empty_metrics()

    tp = sum(1 for item in samples if item.expected_malicious and item.final_detected)
    tn = sum(1 for item in samples if not item.expected_malicious and not item.final_detected)
    fp = sum(1 for item in samples if not item.expected_malicious and item.final_detected)
    fn = sum(1 for item in samples if item.expected_malicious and not item.final_detected)
    total = len(samples)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    latencies = [item.latency_ms for item in samples if item.latency_ms is not None]

    contribution = compute_ml_contribution(samples)
    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "roc_auc": None,
        "verdict_agreement": deterministic_ml_agreement(samples),
        "confidence_delta_p95": None,
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "latency_ms_p99": percentile(latencies, 99),
        "throughput_per_second": 1000.0 / statistics.mean(latencies) if latencies else None,
        "memory_mb_peak": None,
        "ml_contribution": contribution,
    }


def compute_ml_contribution(samples: list[PipelineSample]) -> dict[str, int]:
    contribution = {
        "ml_only": 0,
        "ml_assisted": 0,
        "deterministic_only": 0,
        "missed": 0,
    }
    for item in samples:
        if not item.expected_malicious:
            continue
        if item.ml_detected and not item.deterministic_detected:
            contribution["ml_only"] += 1
        elif item.ml_detected and item.deterministic_detected:
            contribution["ml_assisted"] += 1
        elif item.deterministic_detected:
            contribution["deterministic_only"] += 1
        else:
            contribution["missed"] += 1
    return contribution


def deterministic_ml_agreement(samples: list[PipelineSample]) -> float | None:
    if not samples:
        return None
    agreed = sum(1 for item in samples if item.deterministic_detected == item.ml_detected)
    return agreed / len(samples)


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
    *,
    samples_count: int,
    min_accuracy: float | None,
    max_fpr: float | None,
    max_fnr: float | None,
    min_ml_contribution_rate: float | None,
) -> tuple[str, list[dict[str, str]]]:
    if samples_count == 0:
        return "fail", [{"name": "pipeline_replay", "status": "fail", "details": "No replay samples were evaluated."}]

    thresholds = [
        ("accuracy", min_accuracy, "min"),
        ("false_positive_rate", max_fpr, "max"),
        ("false_negative_rate", max_fnr, "max"),
    ]
    checks: list[dict[str, str]] = []
    configured = False
    failed = False

    for metric_name, threshold, direction in thresholds:
        if threshold is None:
            continue
        configured = True
        value = metrics.get(metric_name)
        passed = value is not None and (value >= threshold if direction == "min" else value <= threshold)
        failed = failed or not passed
        checks.append(
            {
                "name": f"quality_gate_{metric_name}",
                "status": "pass" if passed else "fail",
                "details": f"{metric_name}={value}; threshold {direction} {threshold}.",
            }
        )

    if min_ml_contribution_rate is not None:
        configured = True
        contribution = metrics["ml_contribution"]
        malicious_total = sum(contribution.values())
        ml_supported = contribution["ml_only"] + contribution["ml_assisted"]
        rate = ml_supported / malicious_total if malicious_total else 0.0
        passed = rate >= min_ml_contribution_rate
        failed = failed or not passed
        checks.append(
            {
                "name": "quality_gate_ml_contribution_rate",
                "status": "pass" if passed else "fail",
                "details": f"ml_contribution_rate={rate}; threshold min {min_ml_contribution_rate}.",
            }
        )

    if not configured:
        return "partial", [
            {
                "name": "quality_thresholds",
                "status": "warning",
                "details": "No ML-5 quality thresholds were configured; replay metrics are evidence only.",
            }
        ]

    return ("fail" if failed else "pass"), checks


def build_report(
    *,
    report_id: str,
    git_commit: str,
    command: str,
    fixture_path: Path | None,
    fixture: dict[str, Any],
    samples: list[PipelineSample],
    metrics: dict[str, Any],
    status: str,
    checks: list[dict[str, str]],
    claim_boundary: str,
) -> dict[str, Any]:
    malware_count = sum(1 for sample in samples if sample.expected_malicious)
    goodware_count = sum(1 for sample in samples if sample.label in BENIGN_LABELS)
    unknown_count = len(samples) - malware_count - goodware_count
    fixture_ref = str(fixture_path) if fixture_path else "synthetic://tamandua/ml5-pipeline-contract"

    artifacts = [{"name": "pipeline_replay_fixture", "path": fixture_ref, "sha256": file_sha256(fixture_path) if fixture_path else None}]
    return {
        "api_version": "tamandua.io/ml-benchmark-report/v1",
        "kind": "MLBenchmarkReport",
        "metadata": {
            "report_id": report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-ml5-pipeline-benchmark",
            "git_commit": git_commit,
            "command": command,
        },
        "lane": "ML-5",
        "subject": {
            "type": "tamandua_pipeline",
            "name": fixture.get("subject", {}).get("name", "tamandua-full-detection-pipeline"),
            "version": fixture.get("subject", {}).get("version", "workspace"),
            "artifact_hashes": {},
            "input_contract": {
                "name": "tamandua-pipeline-replay-v1",
                "input_name": "pipeline_replay_events",
                "shape": ["replay-fixture"],
                "preprocessing": "Fixture records deterministic and ML verdicts after safe replay/lab execution.",
                "threshold": None,
            },
        },
        "dataset": {
            "dataset_id": fixture.get("dataset_id", "ml5-pipeline-contract-smoke"),
            "manifest_ref": fixture_ref,
            "sample_counts": {
                "total": len(samples),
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


def write_report(report: dict[str, Any], output: Path, markdown_output: Path | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if markdown_output:
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    contribution = metrics["ml_contribution"]
    return "\n".join(
        [
            "# ML-5 Full Tamandua Pipeline Benchmark",
            "",
            f"Report: `{report['metadata']['report_id']}`",
            f"Status: `{report['quality_gate']['status']}`",
            f"Dataset: `{report['dataset']['dataset_id']}`",
            f"Samples: `{report['dataset']['sample_counts']['total']}`",
            "",
            "## Metrics",
            "",
            f"- Accuracy: `{metrics['accuracy']}`",
            f"- False positive rate: `{metrics['false_positive_rate']}`",
            f"- False negative rate: `{metrics['false_negative_rate']}`",
            f"- Verdict agreement: `{metrics['verdict_agreement']}`",
            f"- Latency p95 ms: `{metrics['latency_ms_p95']}`",
            "",
            "## ML Contribution",
            "",
            f"- ML-only: `{contribution['ml_only']}`",
            f"- ML-assisted: `{contribution['ml_assisted']}`",
            f"- Deterministic-only: `{contribution['deterministic_only']}`",
            f"- Missed: `{contribution['missed']}`",
            "",
            "## Claim Boundary",
            "",
            report["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lane ML-5 full Tamandua pipeline benchmark")
    parser.add_argument("--fixture", default=None, help="Replay fixture JSON with deterministic and ML verdicts")
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--quality-gate-min-accuracy", type=float, default=None)
    parser.add_argument("--quality-gate-max-fpr", type=float, default=None)
    parser.add_argument("--quality-gate-max-fnr", type=float, default=None)
    parser.add_argument("--quality-gate-min-ml-contribution-rate", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run_contract:
        fixture: dict[str, Any] = {
            "fixture_id": "ml5-pipeline-contract-dry-run",
            "dataset_id": "ml5-pipeline-contract-smoke",
            "samples": [],
        }
        fixture_path = None
        samples: list[PipelineSample] = []
        metrics = empty_metrics()
        status = "not_run"
        checks = [{"name": "pipeline_replay", "status": "not_run", "details": "Dry-run contract mode does not replay Tamandua events."}]
        claim_boundary = "ML-5 contract dry run only. Does not benchmark platform detection impact."
    else:
        if not args.fixture:
            raise SystemExit("--fixture is required unless --dry-run-contract is set")
        fixture_path = Path(args.fixture)
        fixture = load_fixture(fixture_path)
        samples = parse_samples(fixture)
        metrics = compute_metrics(samples)
        status, checks = evaluate_quality_gates(
            metrics,
            samples_count=len(samples),
            min_accuracy=args.quality_gate_min_accuracy,
            max_fpr=args.quality_gate_max_fpr,
            max_fnr=args.quality_gate_max_fnr,
            min_ml_contribution_rate=args.quality_gate_min_ml_contribution_rate,
        )
        claim_boundary = (
            "ML-5 replay fixture benchmark. Supports platform detection impact claims only for the fixture corpus, "
            "enabled deterministic detectors, ML model, and Tamandua build recorded by the report."
        )

    report = build_report(
        report_id=args.report_id,
        git_commit=args.git_commit,
        command=" ".join(sys.argv),
        fixture_path=fixture_path,
        fixture=fixture,
        samples=samples,
        metrics=metrics,
        status=status,
        checks=checks,
        claim_boundary=claim_boundary,
    )
    write_report(report, Path(args.output), Path(args.markdown_output) if args.markdown_output else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
