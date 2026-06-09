from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml6_holdout_robustness_benchmark import (
    build_report,
    compute_metrics,
    evaluate_quality_gates,
    parse_predictions,
    robustness_details,
)


def test_compute_holdout_metrics_and_degradation() -> None:
    predictions = parse_predictions(
        {
            "samples": [
                {"sample_id": "m1", "label": "malware", "source": "malwarebazaar", "collection_month": "2026-01", "predicted_malicious": True, "latency_ms": 10},
                {"sample_id": "m2", "label": "malware", "source": "vx-underground", "collection_month": "2026-02", "predicted_malicious": False, "latency_ms": 20},
                {"sample_id": "g1", "label": "goodware", "source": "system-goodware", "collection_month": "2026-02", "predicted_malicious": False, "latency_ms": 30},
            ]
        }
    )

    metrics = compute_metrics(predictions)
    details = robustness_details(predictions)

    assert metrics["recall"] == 0.5
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["ml_contribution"] == {"ml_only": 1, "ml_assisted": 0, "deterministic_only": 0, "missed": 1}
    assert details["by_source"]["vx-underground"]["recall"] == 0.0
    assert details["recall_degradation_earliest_to_latest"] == 1.0


def test_evaluate_quality_gates_partial_without_thresholds() -> None:
    status, checks = evaluate_quality_gates(
        {"recall": 1.0, "false_positive_rate": 0.0},
        {"recall_degradation_earliest_to_latest": 0.0},
        predictions_count=1,
        min_recall=None,
        max_fpr=None,
        max_recall_degradation=None,
    )

    assert status == "partial"
    assert checks[0]["status"] == "warning"


def test_evaluate_quality_gates_pass_with_thresholds() -> None:
    status, checks = evaluate_quality_gates(
        {"recall": 0.95, "false_positive_rate": 0.01},
        {"recall_degradation_earliest_to_latest": 0.02},
        predictions_count=10,
        min_recall=0.9,
        max_fpr=0.02,
        max_recall_degradation=0.05,
    )

    assert status == "pass"
    assert {check["status"] for check in checks} == {"pass"}


def test_build_report_is_contract_shaped() -> None:
    report = build_report(
        report_id="ml6_holdout_contract_test",
        git_commit="workspace",
        command="pytest",
        fixture_path=None,
        details_path=None,
        fixture={"fixture_id": "test", "dataset_id": "fixture-test"},
        predictions=[],
        metrics=compute_metrics([]),
        details=robustness_details([]),
        status="not_run",
        checks=[{"name": "holdout_predictions", "status": "not_run", "details": "dry-run"}],
        claim_boundary="Dry-run report for ML-6 contract validation only.",
    )

    assert report["api_version"] == "tamandua.io/ml-benchmark-report/v1"
    assert report["lane"] == "ML-6"
    assert report["subject"]["type"] == "holdout_robustness"
    json.dumps(report)
