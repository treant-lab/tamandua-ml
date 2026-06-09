from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml5_pipeline_benchmark import (
    build_report,
    compute_metrics,
    evaluate_quality_gates,
    parse_samples,
)


def test_compute_ml5_metrics_and_contribution() -> None:
    samples = parse_samples(
        {
            "samples": [
                {"sample_id": "m1", "label": "malware", "deterministic_detected": False, "ml_detected": True, "latency_ms": 10},
                {"sample_id": "m2", "label": "malware", "deterministic_detected": True, "ml_detected": True, "latency_ms": 20},
                {"sample_id": "m3", "label": "malware", "deterministic_detected": True, "ml_detected": False, "latency_ms": 30},
                {"sample_id": "m4", "label": "malware", "deterministic_detected": False, "ml_detected": False, "latency_ms": 40},
                {"sample_id": "g1", "label": "goodware", "deterministic_detected": False, "ml_detected": False, "latency_ms": 50},
            ]
        }
    )

    metrics = compute_metrics(samples)

    assert metrics["accuracy"] == 0.8
    assert metrics["false_negative_rate"] == 0.25
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["verdict_agreement"] == 0.6
    assert metrics["ml_contribution"] == {
        "ml_only": 1,
        "ml_assisted": 1,
        "deterministic_only": 1,
        "missed": 1,
    }


def test_evaluate_quality_gates_partial_without_thresholds() -> None:
    status, checks = evaluate_quality_gates(
        {"accuracy": 1.0, "false_positive_rate": 0.0, "false_negative_rate": 0.0, "ml_contribution": {"ml_only": 1, "ml_assisted": 0, "deterministic_only": 0, "missed": 0}},
        samples_count=1,
        min_accuracy=None,
        max_fpr=None,
        max_fnr=None,
        min_ml_contribution_rate=None,
    )

    assert status == "partial"
    assert checks[0]["status"] == "warning"


def test_evaluate_quality_gates_pass_with_thresholds() -> None:
    status, checks = evaluate_quality_gates(
        {"accuracy": 1.0, "false_positive_rate": 0.0, "false_negative_rate": 0.0, "ml_contribution": {"ml_only": 1, "ml_assisted": 1, "deterministic_only": 0, "missed": 0}},
        samples_count=2,
        min_accuracy=0.99,
        max_fpr=0.01,
        max_fnr=0.01,
        min_ml_contribution_rate=0.5,
    )

    assert status == "pass"
    assert {check["status"] for check in checks} == {"pass"}


def test_build_report_is_contract_shaped() -> None:
    report = build_report(
        report_id="ml5_pipeline_contract_test",
        git_commit="workspace",
        command="pytest",
        fixture_path=None,
        fixture={"fixture_id": "test", "dataset_id": "fixture-test"},
        samples=[],
        metrics=compute_metrics([]),
        status="not_run",
        checks=[{"name": "pipeline_replay", "status": "not_run", "details": "dry-run"}],
        claim_boundary="Dry-run report for ML-5 contract validation only.",
    )

    assert report["api_version"] == "tamandua.io/ml-benchmark-report/v1"
    assert report["lane"] == "ML-5"
    assert report["subject"]["type"] == "tamandua_pipeline"
    assert report["metrics"]["ml_contribution"]["ml_only"] == 0
    json.dumps(report)
