from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from generate_model_card import production_readiness, render_model_card


def test_production_readiness_rejects_smoke_partial_report() -> None:
    report = {"quality_gate": {"status": "partial"}}
    manifest = {
        "metadata": {
            "purpose": "smoke",
            "claim_boundary": "Validates manifest shape only; not valid for production detection claims.",
        }
    }
    contract = {"quality_gates": {"status": "partial"}}

    readiness, reasons = production_readiness(report, manifest, contract)

    assert readiness == "not_production_ready"
    assert "benchmark quality gate is `partial`" in reasons
    assert "dataset purpose is `smoke`" in reasons
    assert "model contract quality gate is `partial`" in reasons


def test_production_readiness_rejects_generic_passed_inputs() -> None:
    report = {"quality_gate": {"status": "pass"}}
    manifest = {"metadata": {"purpose": "test", "claim_boundary": "Governed holdout."}}
    contract = {"quality_gates": {"status": "pass"}}

    readiness, reasons = production_readiness(report, manifest, contract)

    assert readiness == "not_production_ready"
    assert "benchmark lane is `None`" in reasons
    assert "dataset purpose is not `training`" in reasons


def test_production_readiness_accepts_canonical_ml1_candidate() -> None:
    report = {
        "metadata": {"report_id": "ml_prod_candidate_v1_ml1"},
        "lane": "ML-1",
        "subject": {"version": "ml-prod-candidate-v1"},
        "dataset": {
            "dataset_id": "ml-prod-candidate-v1",
            "manifest_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            "sample_counts": {"total": 20000, "malware": 10000, "goodware": 10000, "unknown": 0},
        },
        "quality_gate": {"status": "pass"},
    }
    manifest = {
        "metadata": {
            "dataset_id": "ml-prod-candidate-v1",
            "purpose": "training",
            "claim_boundary": "Governed production candidate training manifest.",
        }
    }
    contract = {"quality_gates": {"status": "pass"}}

    readiness, reasons = production_readiness(report, manifest, contract)

    assert readiness == "production_candidate"
    assert reasons == ["all supplied evidence gates are pass"]


def test_render_model_card_includes_claim_boundary_and_metrics() -> None:
    report = {
        "lane": "ML-1",
        "subject": {"type": "pytorch_model", "name": "malware-smell", "version": "smoke", "input_contract": {"name": "contract", "shape": [1, 3, 64, 64], "threshold": 0.5}},
        "dataset": {"dataset_id": "dataset", "sample_counts": {"total": 2, "malware": 1, "goodware": 1, "unknown": 0}},
        "metrics": {"accuracy": 0.5, "recall": 0.0, "false_negative_rate": 1.0},
        "quality_gate": {"status": "partial", "checks": [{"name": "quality_thresholds", "status": "warning"}]},
        "claim_boundary": "Standalone benchmark only.",
    }
    manifest = {
        "metadata": {"dataset_id": "dataset", "purpose": "smoke", "claim_boundary": "Not valid for production detection claims."},
        "storage": {"raw_samples_in_git": False, "raw_sample_storage": "synthetic://fixture"},
    }
    contract = {
        "model": {"architecture": "VGG-19 encoder", "labels": ["benign", "unknown_malware"]},
        "quality_gates": {"status": "partial", "checks": [{"name": "parity", "status": "not_run"}]},
    }

    card = render_model_card(
        report=report,
        manifest=manifest,
        contract=contract,
        benchmark_path=Path("benchmark.json"),
        manifest_path=Path("manifest.json"),
        contract_path=Path("contract.json"),
    )

    assert "Readiness: `not_production_ready`" in card
    assert "- Accuracy: `0.5`" in card
    assert "Standalone benchmark only." in card
    assert "This model card records evidence only." in card
