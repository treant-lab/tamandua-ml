from __future__ import annotations

import base64
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml4_api_benchmark import (
    EndpointResult,
    build_report,
    compute_endpoint_metrics,
    default_samples,
    evaluate_status,
)


def test_default_samples_build_valid_prediction_payloads() -> None:
    samples = default_samples(2)

    assert [sample.label for sample in samples] == ["goodware", "malware"]
    for sample in samples:
        payload = sample.payload
        assert len(payload["sha256"]) == 64
        assert base64.b64decode(payload["binary_content"])
        assert payload["metadata"]["source"] == "ml4-api-benchmark-synthetic"


def test_compute_endpoint_metrics() -> None:
    metrics = compute_endpoint_metrics(
        [
            EndpointResult("GET /health", "GET", "/health", 200, 10.0, True),
            EndpointResult("POST /predict", "POST", "/predict", 500, 30.0, False, "error"),
        ]
    )

    assert metrics["endpoint_success_rate"] == 0.5
    assert metrics["endpoint_successful"] == 1
    assert metrics["endpoint_total"] == 2
    assert metrics["latency_ms_p50"] == 20.0


def test_evaluate_status_partial_without_threshold() -> None:
    status, checks = evaluate_status({"endpoint_success_rate": 1.0}, None)

    assert status == "partial"
    assert checks[0]["status"] == "warning"


def test_evaluate_status_passes_with_threshold() -> None:
    status, checks = evaluate_status({"endpoint_success_rate": 1.0}, 1.0)

    assert status == "pass"
    assert checks[0]["status"] == "pass"


def test_build_report_is_contract_shaped() -> None:
    report = build_report(
        report_id="ml4_api_contract_test",
        git_commit="workspace",
        command="pytest",
        base_url="http://test",
        sample_count=4,
        endpoint_results=[],
        endpoint_metrics={"endpoint_success_rate": 0.0},
        status="not_run",
        checks=[{"name": "api_execution", "status": "not_run", "details": "dry-run"}],
        claim_boundary="Dry-run report for ML-4 contract validation only.",
    )

    assert report["api_version"] == "tamandua.io/ml-benchmark-report/v1"
    assert report["lane"] == "ML-4"
    assert report["subject"]["type"] == "ml_service"
    assert "endpoint_results" not in report
    json.dumps(report)
