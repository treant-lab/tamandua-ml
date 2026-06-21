from __future__ import annotations

import sys
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave3_ml6_readiness_probe as probe  # noqa: E402


def candidate_ml1_report() -> dict:
    return {
        "lane": "ML-1",
        "dataset": {
            "dataset_id": "ml-prod-candidate-v1",
            "manifest_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            "sample_counts": {"total": 2, "malware": 1, "goodware": 1, "unknown": 0},
        },
        "quality_gate": {"status": "pass"},
    }


def vx_inventory_payload(*, used_in_training: bool = False) -> dict:
    return {
        "api_version": "tamandua.io/ml-vx-underground-inventory/v1",
        "kind": "VxUndergroundInTheWildInventory",
        "metadata": {
            "created_at": "2026-06-04T19:02:00Z",
            "listing_url": "https://vx-underground.org/Samples/InTheWild%20Collection/Downloadable%20Releases",
            "collection_method": "browser_observed_after_script_fetch_403",
            "script_fetch_status": "blocked_http_403",
            "archive_downloaded": False,
            "inventory_role": "holdout_candidate",
            "used_in_training": used_in_training,
            "raw_archives_in_repo": False,
            "archive_extraction_performed": False,
            "endpoint_exposed": False,
            "claim_boundary": "Inventory metadata only. Does not download, extract, execute, classify, or train on malware samples.",
        },
        "archives": [
            {
                "release_id": "0161",
                "filename": "InTheWild.0161.7z",
                "url": "",
                "listed_size": "33,461.54 MB",
                "listed_modified": "2025/04/23",
                "source": "vx-underground-inthewild-browser-observed",
            }
        ],
    }


def write_candidate_model_artifacts(contract: Path, card: Path, *, contract_status: str = "pass", readiness: str = "production_candidate") -> None:
    contract.write_text(
        json.dumps({"artifact": {"sha256": "0" * 64, "size_bytes": 4}, "quality_gates": {"status": contract_status}}),
        encoding="utf-8",
    )
    card.write_text(
        f"Readiness: `{readiness}`\nModel contract: ml-prod-candidate-v1-model-contract.json\n",
        encoding="utf-8",
    )


def write_ml1_readiness(path: Path, *, ready: bool = True, mismatch_count: int = 0, guards_unset: bool = True) -> None:
    path.write_text(
        json.dumps(
            {
                "ready_for_ml1_candidate": ready,
                "blockers": [] if ready else ["blocked"],
                "source": {
                    "source_status_summary": {
                        "ml_execution_master_handoff_lab_guard_proof_mismatch_count": mismatch_count,
                        "ml_execution_master_handoff_ml_lab_standby_guards_unset": guards_unset,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def write_ml5_readiness(path: Path, *, ready: bool = True) -> None:
    path.write_text(
        json.dumps(
            {
                "ready_for_ml5_pipeline_replay": ready,
                "blockers": [] if ready else ["blocked"],
                "source": {
                    "source_status_summary": {
                        "goal_complete": False,
                        "completion_state": "partial_evidence",
                        "goal_missing_requirements": 9,
                        "goal_required_evidence_total": 16,
                        "goal_present_required_evidence": 5,
                        "goal_usable_required_evidence": 1,
                        "goal_missing_required_evidence": 11,
                        "goal_unusable_present_required_evidence": 4,
                        "next_unproven_requirement_id": "wave1_governed_acquisition",
                        "next_unproven_requirement_phase": "01-wave1-manifest-publication",
                        "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                        "missing_requirement_ids": ["wave1_governed_acquisition"],
                        "evidence_status_summary": {"missing": 11},
                        "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_build_report_blocks_on_missing_holdout_dependencies(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness, ready=False)
    vx_inventory = tmp_path / "ml-vx-inthewild-inventory.json"
    vx_inventory.write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=tmp_path / "ml-prod-candidate-v1-ml1.json",
        model_contract=tmp_path / "ml-prod-candidate-v1-model-contract.json",
        model_card=tmp_path / "ml-prod-candidate-v1-model-card.md",
        vx_inventory=vx_inventory,
        holdout_outcomes=tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
        launcher=launcher,
        environ={},
    )

    assert report["ready_for_ml6_holdout"] is False
    assert "wave2_ml1_readiness_blocked" in report["blockers"]
    assert "missing_ml1_benchmark_report" in report["blockers"]
    assert "missing_ml1_model_contract" in report["blockers"]
    assert "missing_ml1_model_card" in report["blockers"]
    assert "missing_env:TAMANDUA_ML_TRAINING_CUTOFF" in report["blockers"]
    assert "missing_ml6_holdout_prediction_outcomes" in report["blockers"]
    assert report["source"]["ml1_report_validation"] == "missing"
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert next(check for check in report["checks"] if check["name"] == "ml1_report_quality_gate_passed")["passed"] is False
    assert next(check for check in report["checks"] if check["name"] == "training_cutoff_iso8601")["passed"] is False
    assert report["operator_sequence"][1]["required_env"]["TAMANDUA_ALLOW_ML_HOLDOUT"] == "1"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_HOLDOUT = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_HOLDOUT -ErrorAction SilentlyContinue"
    )


def test_build_report_ready_when_holdout_dependencies_exist(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    write_ml1_readiness(ml1_readiness)
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness)
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "vx": tmp_path / "ml-vx-inthewild-inventory.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
    }
    paths["ml1"].write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])
    paths["vx"].write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")
    paths["outcomes"].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        vx_inventory=paths["vx"],
        holdout_outcomes=paths["outcomes"],
        launcher=launcher,
        environ={"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-04T20:00:00Z"},
    )

    assert report["ready_for_ml6_holdout"] is True
    assert report["blockers"] == []
    assert report["source"]["source_status_summary"]["wave2_ml1_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["wave2_ml1_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_present"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_valid"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_status"] == "pass"
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_passed"] is True
    assert report["source"]["source_status_summary"]["ml1_model_card_references_contract"] is True
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness"] == "production_candidate"
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness_production_candidate"] is True
    assert report["source"]["source_status_summary"]["training_cutoff_iso8601"] is True
    assert report["source"]["source_status_summary"]["vx_inventory_contract_valid"] is True
    assert report["source"]["source_status_summary"]["vx_inventory_archive_count"] == 1
    assert report["source"]["source_status_summary"]["vx_inventory_role"] == "holdout_candidate"
    assert report["source"]["source_status_summary"]["vx_inventory_used_in_training"] is False
    assert report["source"]["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert "-Execute" not in report["operator_sequence"][0]["command"]
    assert "-Execute" in report["operator_sequence"][1]["command"]
    assert "$env:TAMANDUA_ALLOW_ML_HOLDOUT" not in report["operator_sequence"][1]["command"]


def test_build_report_blocks_when_ml1_lab_guard_proof_mismatches(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    write_ml1_readiness(ml1_readiness, mismatch_count=1)
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness)
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "vx": tmp_path / "ml-vx-inthewild-inventory.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
    }
    paths["ml1"].write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    paths["vx"].write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")
    paths["outcomes"].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        vx_inventory=paths["vx"],
        holdout_outcomes=paths["outcomes"],
        launcher=launcher,
        environ={"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-04T20:00:00Z"},
    )

    assert report["ready_for_ml6_holdout"] is False
    assert "wave2_ml1_lab_guard_proof_mismatch" in report["blockers"]


def test_build_report_blocks_when_ml1_lab_guards_are_set(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    write_ml1_readiness(ml1_readiness, guards_unset=False)
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness)
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "vx": tmp_path / "ml-vx-inthewild-inventory.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
    }
    paths["ml1"].write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    paths["vx"].write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")
    paths["outcomes"].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        vx_inventory=paths["vx"],
        holdout_outcomes=paths["outcomes"],
        launcher=launcher,
        environ={"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-04T20:00:00Z"},
    )

    assert report["ready_for_ml6_holdout"] is False
    assert "wave2_ml1_lab_execution_guards_set" in report["blockers"]


def test_build_report_blocks_when_vx_inventory_is_marked_training(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    write_ml1_readiness(ml1_readiness)
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness)
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "vx": tmp_path / "ml-vx-inthewild-inventory.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
    }
    paths["ml1"].write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    paths["vx"].write_text(json.dumps(vx_inventory_payload(used_in_training=True)), encoding="utf-8")
    paths["outcomes"].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        vx_inventory=paths["vx"],
        holdout_outcomes=paths["outcomes"],
        launcher=launcher,
        environ={"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-04T20:00:00Z"},
    )

    assert report["ready_for_ml6_holdout"] is False
    assert "vx_inventory_used_in_training" in report["blockers"]
    assert report["source"]["source_status_summary"]["vx_inventory_used_in_training"] is True


def test_build_report_blocks_when_model_contract_quality_gate_not_pass(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    write_ml1_readiness(ml1_readiness)
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness)
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "vx": tmp_path / "ml-vx-inthewild-inventory.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
    }
    paths["ml1"].write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"], contract_status="fail")
    paths["vx"].write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")
    paths["outcomes"].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        vx_inventory=paths["vx"],
        holdout_outcomes=paths["outcomes"],
        launcher=launcher,
        environ={"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-04T20:00:00Z"},
    )

    assert report["ready_for_ml6_holdout"] is False
    assert "ml1_model_contract_quality_gate_not_pass" in report["blockers"]


def test_build_report_blocks_when_model_card_not_production_candidate(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml6_holdout_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    write_ml1_readiness(ml1_readiness)
    ml5_readiness = tmp_path / "ml5-readiness.json"
    write_ml5_readiness(ml5_readiness)
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "vx": tmp_path / "ml-vx-inthewild-inventory.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
    }
    paths["ml1"].write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"], readiness="not_production_ready")
    paths["vx"].write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")
    paths["outcomes"].write_text("{}", encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml5_readiness_path=ml5_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        vx_inventory=paths["vx"],
        holdout_outcomes=paths["outcomes"],
        launcher=launcher,
        environ={"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-04T20:00:00Z"},
    )

    assert report["ready_for_ml6_holdout"] is False
    assert "ml1_model_card_not_production_candidate" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness"] == "not_production_ready"
