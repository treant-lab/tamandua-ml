from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml1_model_benchmark import (
    Prediction,
    build_report,
    compute_metrics,
    empty_metrics,
    evaluate_quality_gates,
    is_production_candidate_run,
    load_manifest,
    select_samples,
    validate_production_candidate_run,
)


def test_select_samples_filters_supported_splits_and_labels() -> None:
    manifest = {
        "samples": [
            {
                "sample_id": "good-1",
                "sha256": "a" * 64,
                "label": "goodware",
                "split": "test",
                "storage_ref": "synthetic://good-1",
                "family": None,
                "raw_malware": False,
            },
            {
                "sample_id": "mal-1",
                "sha256": "b" * 64,
                "label": "malware",
                "split": "holdout",
                "storage_ref": "synthetic://mal-1",
                "family": "synthetic",
                "raw_malware": False,
            },
            {
                "sample_id": "unknown-1",
                "sha256": "c" * 64,
                "label": "unknown",
                "split": "test",
                "storage_ref": "synthetic://unknown-1",
                "family": None,
                "raw_malware": False,
            },
        ]
    }

    samples = select_samples(manifest, {"test", "holdout"}, None)

    assert [sample.sample_id for sample in samples] == ["good-1", "mal-1"]


def test_compute_metrics_binary_classification() -> None:
    metrics = compute_metrics(
        [
            Prediction("tp", expected=1, predicted=1, confidence=0.9, latency_ms=10.0),
            Prediction("tn", expected=0, predicted=0, confidence=0.8, latency_ms=20.0),
            Prediction("fp", expected=0, predicted=1, confidence=0.7, latency_ms=30.0),
            Prediction("fn", expected=1, predicted=0, confidence=0.6, latency_ms=40.0),
        ]
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["latency_ms_p50"] == 25.0
    assert metrics["ml_contribution"]["missed"] == 1


def test_dry_run_report_matches_benchmark_contract(tmp_path: Path) -> None:
    manifest_path = ROOT / "docs" / "apps" / "tamandua_ml" / "examples" / "ml_dataset_manifest_smoke_v1.json"
    manifest = load_manifest(manifest_path)
    samples = select_samples(manifest, {"smoke"}, None)

    report = build_report(
        report_id="ml1_contract_dry_run_test",
        git_commit="workspace",
        command="pytest",
        manifest=manifest,
        manifest_path=manifest_path,
        model_dir=tmp_path,
        model_version="test",
        samples=samples,
        metrics=empty_metrics(),
        status="not_run",
        checks=[{"name": "dry_run", "status": "not_run", "details": "test"}],
        claim_boundary="Dry-run report for contract validation only.",
    )

    assert report["api_version"] == "tamandua.io/ml-benchmark-report/v1"
    assert report["lane"] == "ML-1"
    assert report["quality_gate"]["status"] == "not_run"
    assert report["dataset"]["sample_counts"] == {
        "total": 2,
        "malware": 1,
        "goodware": 1,
        "unknown": 0,
    }
    json.dumps(report)


def test_quality_gates_are_partial_without_thresholds() -> None:
    metrics = compute_metrics([Prediction("tn", expected=0, predicted=0, confidence=0.9, latency_ms=1.0)])

    status, checks = evaluate_quality_gates(
        metrics,
        predictions_count=1,
        min_accuracy=None,
        max_fpr=None,
        max_fnr=None,
    )

    assert status == "partial"
    assert checks[0]["name"] == "quality_thresholds"
    assert checks[0]["status"] == "warning"


def test_quality_gates_can_pass_with_thresholds() -> None:
    metrics = compute_metrics([Prediction("tn", expected=0, predicted=0, confidence=0.9, latency_ms=1.0)])

    status, checks = evaluate_quality_gates(
        metrics,
        predictions_count=1,
        min_accuracy=1.0,
        max_fpr=0.0,
        max_fnr=0.0,
    )

    assert status == "pass"
    assert all(check["status"] == "pass" for check in checks)


def production_candidate_manifest() -> dict:
    return {
        "metadata": {
            "dataset_id": "ml-prod-candidate-v1",
            "purpose": "training",
        },
        "samples": [
            {
                "sample_id": "test-goodware-1",
                "sha256": "a" * 64,
                "label": "goodware",
                "split": "test",
                "storage_ref": "external://tamandua-ml-production/test/" + ("a" * 64),
                "family": None,
                "raw_malware": False,
            },
            {
                "sample_id": "test-malware-1",
                "sha256": "b" * 64,
                "label": "malware",
                "split": "test",
                "storage_ref": "external://tamandua-ml-production/test/" + ("b" * 64),
                "family": "loader",
                "raw_malware": True,
            },
        ],
    }


def production_candidate_args(**overrides) -> Namespace:
    values = {
        "report_id": "ml_prod_candidate_v1_ml1",
        "model_version": "ml-prod-candidate-v1",
        "dry_run_contract": False,
        "max_samples": None,
        "allow_synthetic": False,
        "quality_gate_min_accuracy": 0.95,
        "quality_gate_max_fpr": 0.02,
        "quality_gate_max_fnr": 0.10,
    }
    values.update(overrides)
    return Namespace(**values)


def test_production_candidate_guard_accepts_full_canonical_test_run() -> None:
    manifest = production_candidate_manifest()
    args = production_candidate_args()
    samples = select_samples(manifest, {"test"}, None)

    assert is_production_candidate_run(args, manifest) is True
    validate_production_candidate_run(
        args=args,
        manifest=manifest,
        manifest_path=ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
        samples=samples,
    )


def test_production_candidate_guard_rejects_max_samples() -> None:
    manifest = production_candidate_manifest()
    args = production_candidate_args(max_samples=1)
    samples = select_samples(manifest, {"test"}, args.max_samples)

    try:
        validate_production_candidate_run(
            args=args,
            manifest=manifest,
            manifest_path=ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            samples=samples,
        )
    except ValueError as exc:
        assert "--max-samples is not allowed" in str(exc)
    else:
        raise AssertionError("expected production candidate run with --max-samples to fail")


def test_production_candidate_guard_rejects_synthetic_or_wrong_manifest() -> None:
    manifest = production_candidate_manifest()
    manifest["samples"][0]["storage_ref"] = "synthetic://tamandua/goodware"
    args = production_candidate_args(allow_synthetic=True)
    samples = select_samples(manifest, {"test"}, None)

    try:
        validate_production_candidate_run(
            args=args,
            manifest=manifest,
            manifest_path=ROOT / "docs/apps/tamandua_ml/examples/ml_dataset_manifest_smoke_v1.json",
            samples=samples,
        )
    except ValueError as exc:
        message = str(exc)
        assert "--allow-synthetic is not allowed" in message
        assert "dataset manifest must be docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json" in message
        assert "must not use synthetic storage refs" in message
    else:
        raise AssertionError("expected production candidate run with synthetic data to fail")


def test_production_candidate_guard_rejects_missing_thresholds() -> None:
    manifest = production_candidate_manifest()
    args = production_candidate_args(quality_gate_max_fnr=None)
    samples = select_samples(manifest, {"test"}, None)

    try:
        validate_production_candidate_run(
            args=args,
            manifest=manifest,
            manifest_path=ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            samples=samples,
        )
    except ValueError as exc:
        assert "requires accuracy, FPR, and FNR quality thresholds" in str(exc)
    else:
        raise AssertionError("expected production candidate run without all thresholds to fail")
