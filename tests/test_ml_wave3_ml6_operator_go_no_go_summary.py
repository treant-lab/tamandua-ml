from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave3_ml6_operator_go_no_go_summary as summary  # noqa: E402


def _acceptance() -> dict:
    return {
        "source": {
            "source_status_summary": {
                "goal_complete": False,
                "completion_state": "partial_evidence",
                "goal_missing_requirements": 9,
                "goal_required_evidence_total": 16,
                "goal_present_required_evidence": 7,
                "goal_usable_required_evidence": 1,
                "goal_missing_required_evidence": 9,
                "goal_unusable_present_required_evidence": 6,
                "next_unproven_requirement_id": "wave1_governed_acquisition",
                "next_unproven_requirement_phase": "01-wave1-manifest-publication",
                "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "evidence_status_summary": {"usable": 1},
                "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
            }
        }
    }


def test_build_report_marks_ml6_holdout_go(monkeypatch, tmp_path: Path) -> None:
    acceptance_path = tmp_path / "20260604T-ml-wave1-acceptance-checklist.json"
    acceptance_path.write_text("{}", encoding="utf-8")
    readiness_path = tmp_path / "20260604T-ml-wave3-ml6-readiness-probe.json"
    readiness_path.write_text("{}", encoding="utf-8")
    validation_command = r"powershell -NoProfile -File docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_3_ml6_holdout_launcher.ps1"
    execute_command = validation_command + " -Execute"
    readiness = {
        "ready_for_ml6_holdout": True,
        "blockers": [],
        "configuration": {"holdout_outcomes": r"docs\benchmarks\runs\ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json"},
        "source": {
            "source_status_summary": {
                "wave2_ml1_ready_for_candidate": True,
                "wave2_ml1_lab_guard_proof_mismatch_count": 0,
                "wave2_ml1_ml_lab_standby_guards_unset": True,
                "ml1_benchmark_report_present": True,
                "ml1_model_contract_present": True,
                "ml1_model_contract_valid": True,
                "ml1_model_contract_quality_gate_status": "pass",
                "ml1_model_contract_quality_gate_passed": True,
                "ml1_model_card_present": True,
                "ml1_model_card_nonempty": True,
                "ml1_model_card_references_contract": True,
                "ml1_model_card_readiness": "production_candidate",
                "ml1_model_card_readiness_production_candidate": True,
                "training_cutoff_present": True,
                "training_cutoff_iso8601": True,
                "vx_inventory_present": True,
                "ml6_holdout_prediction_outcomes_present": True,
                "ml6_launcher_exists": True,
                "required_input_count": 3,
                "required_inputs_present": 3,
            }
        },
        "operator_sequence": [
            {"mode": "validation_only", "command": validation_command},
            {
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_HOLDOUT = '1'",
                "command": execute_command,
                "required_env": {"TAMANDUA_ALLOW_ML_HOLDOUT": "1", "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>"},
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_HOLDOUT -ErrorAction SilentlyContinue",
            },
        ],
    }
    monkeypatch.setattr(summary, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(summary, "load_json", lambda path: _acceptance() if "acceptance" in str(path) else readiness)

    report = summary.build_report(
        report_id="test",
        acceptance_checklist_path=acceptance_path,
        ml6_readiness_path=readiness_path,
    )

    assert report["operator_decision"]["ready_for_ml6_holdout_go_no_go"] is True
    assert report["operator_decision"]["decision"] == "go_for_guarded_ml6_holdout"
    assert report["operator_decision"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_HOLDOUT"
    assert report["operator_decision"]["required_cutoff_env"] == "TAMANDUA_ML_TRAINING_CUTOFF"
    assert report["operator_decision"]["authorization_inputs_sha256"]
    assert set(report["source_artifact_hashes"]) == {"wave1_acceptance_checklist", "wave3_ml6_readiness"}
    assert report["source_artifact_hashes"]["wave1_acceptance_checklist"]["path"] == str(acceptance_path)
    assert report["source_artifact_hashes"]["wave1_acceptance_checklist"]["sha256"]
    assert report["source_artifact_hashes"]["wave3_ml6_readiness"]["path"] == str(readiness_path)
    assert report["source_artifact_hashes"]["wave3_ml6_readiness"]["sha256"]
    assert report["operator_sequence"][0]["mode"] == "validation_only"
    assert report["operator_sequence"][0]["required_env"] == {}
    assert report["operator_sequence"][1]["mode"] == "guarded_execute"
    assert report["operator_sequence"][1]["required_env"] == {
        "TAMANDUA_ALLOW_ML_HOLDOUT": "1",
        "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>",
    }
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_HOLDOUT = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_HOLDOUT -ErrorAction SilentlyContinue"
    )
    assert report["source_status_summary"]["operator_guard_commands_preserved"] is True
    assert report["source_status_summary"]["blocker_count"] == 0
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["ml1_model_contract_quality_gate_passed"] is True
    assert report["source_status_summary"]["ml1_model_card_readiness_production_candidate"] is True
    assert next(check for check in report["checks"] if check["name"] == "ml1_candidate_ready_for_holdout")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "operator_sequence_ready")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "operator_guard_commands_preserved")["passed"] is True
