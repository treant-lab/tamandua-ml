from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=ROOT, check=True, text=True, capture_output=True)


def test_build_ml5_pipeline_fixture_cli_then_benchmark(tmp_path: Path) -> None:
    samples_path = tmp_path / "ml5-samples.json"
    fixture_path = tmp_path / "ml5-fixture.json"
    report_path = tmp_path / "ml5-report.json"
    samples_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": "malware-ml-only",
                        "label": "unknown_malware",
                        "deterministic_detected": False,
                        "ml_detected": True,
                        "latency_ms": 10.0,
                    },
                    {
                        "sample_id": "malware-deterministic-only",
                        "label": "trojan",
                        "deterministic_detected": True,
                        "ml_detected": False,
                        "latency_ms": 12.0,
                    },
                    {
                        "sample_id": "malware-assisted",
                        "label": "ransomware",
                        "deterministic_detected": True,
                        "ml_detected": True,
                        "latency_ms": 14.0,
                    },
                    {
                        "sample_id": "goodware-clean",
                        "label": "goodware",
                        "deterministic_detected": False,
                        "ml_detected": False,
                        "latency_ms": 8.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    run_command(
        [
            sys.executable,
            "apps/tamandua_ml/scripts/build_ml5_pipeline_fixture.py",
            "--samples",
            str(samples_path),
            "--output",
            str(fixture_path),
            "--fixture-id",
            "ml5-test-fixture",
            "--dataset-id",
            "ml-prod-candidate-v1",
        ]
    )
    run_command(
        [
            sys.executable,
            "tools/detection_validation/validate_ml_contracts.py",
            "--ml5-pipeline-fixture",
            str(fixture_path),
        ]
    )
    run_command(
        [
            sys.executable,
            "apps/tamandua_ml/scripts/ml5_pipeline_benchmark.py",
            "--fixture",
            str(fixture_path),
            "--quality-gate-min-accuracy",
            "0.95",
            "--quality-gate-max-fpr",
            "0.02",
            "--quality-gate-max-fnr",
            "0.10",
            "--quality-gate-min-ml-contribution-rate",
            "0.10",
            "--output",
            str(report_path),
            "--report-id",
            "ml5_test_report",
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["lane"] == "ML-5"
    assert report["quality_gate"]["status"] == "pass"
    assert report["metrics"]["ml_contribution"]["ml_only"] == 1


def test_build_ml6_holdout_fixture_cli_then_benchmark(tmp_path: Path) -> None:
    samples_path = tmp_path / "ml6-samples.json"
    fixture_path = tmp_path / "ml6-fixture.json"
    report_path = tmp_path / "ml6-report.json"
    details_path = tmp_path / "ml6-details.json"
    samples_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": "mb-2026-06-a",
                        "label": "unknown_malware",
                        "source": "malwarebazaar-post-cutoff",
                        "collection_month": "2026-06",
                        "predicted_malicious": True,
                        "latency_ms": 8.0,
                    },
                    {
                        "sample_id": "vx-2026-07-a",
                        "label": "trojan",
                        "source": "vx-underground-inthewild",
                        "collection_month": "2026-07",
                        "predicted_malicious": True,
                        "latency_ms": 10.0,
                    },
                    {
                        "sample_id": "gw-2026-06-a",
                        "label": "goodware",
                        "source": "goodware-post-cutoff",
                        "collection_month": "2026-06",
                        "predicted_malicious": False,
                        "latency_ms": 6.0,
                    },
                    {
                        "sample_id": "gw-2026-07-a",
                        "label": "benign",
                        "source": "goodware-post-cutoff",
                        "collection_month": "2026-07",
                        "predicted_malicious": False,
                        "latency_ms": 7.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    run_command(
        [
            sys.executable,
            "apps/tamandua_ml/scripts/build_ml6_holdout_fixture.py",
            "--samples",
            str(samples_path),
            "--output",
            str(fixture_path),
            "--fixture-id",
            "ml6-test-fixture",
            "--dataset-id",
            "ml-prod-candidate-v1",
            "--training-cutoff",
            "2026-06-01T00:00:00Z",
        ]
    )
    run_command(
        [
            sys.executable,
            "tools/detection_validation/validate_ml_contracts.py",
            "--ml6-holdout-fixture",
            str(fixture_path),
        ]
    )
    run_command(
        [
            sys.executable,
            "apps/tamandua_ml/scripts/ml6_holdout_robustness_benchmark.py",
            "--fixture",
            str(fixture_path),
            "--details-output",
            str(details_path),
            "--quality-gate-min-recall",
            "0.90",
            "--quality-gate-max-fpr",
            "0.02",
            "--quality-gate-max-recall-degradation",
            "0.10",
            "--output",
            str(report_path),
            "--report-id",
            "ml6_test_report",
        ]
    )

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    vx_source = next(source for source in fixture["holdout_sources"] if source["source_type"] == "vx_underground")
    assert vx_source["role"] == "holdout_candidate"
    assert report["lane"] == "ML-6"
    assert report["quality_gate"]["status"] == "pass"
