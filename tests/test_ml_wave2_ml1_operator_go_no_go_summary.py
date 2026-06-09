from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave2_ml1_operator_go_no_go_summary as summary  # noqa: E402


def _goal_evidence_snapshot() -> dict:
    return {
        "goal_complete": False,
        "completion_state": "partial_evidence",
        "goal_missing_requirements": 9,
        "goal_required_evidence_total": 16,
        "goal_present_required_evidence": 4,
        "goal_usable_required_evidence": 1,
        "goal_missing_required_evidence": 12,
        "goal_unusable_present_required_evidence": 3,
        "next_unproven_requirement_id": "wave1_governed_acquisition",
        "next_unproven_requirement_phase": "01-wave1-manifest-publication",
        "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "evidence_status_summary": {
            "total_required_evidence": 16,
            "present_required_evidence": 4,
            "usable_required_evidence": 1,
            "missing_required_evidence": 12,
            "unusable_present_required_evidence": 3,
            "by_status": {"blocked_artifact": 3, "missing": 12, "usable": 1},
        },
        "next_unproven_requirement": {
            "id": "wave1_governed_acquisition",
            "phase": "01-wave1-manifest-publication",
            "phase_state": "ready_validation_only",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "pending_targets": ["manifest_publish_receipt_incomplete", "missing_canonical_dataset_manifest"],
            "required_evidence": ["wave1 transcript", "acquisition receipt"],
            "missing_or_unusable_evidence": ["wave1 transcript", "acquisition receipt"],
        },
    }


def test_build_report_marks_ml1_candidate_go(monkeypatch, tmp_path: Path) -> None:
    acceptance_path = tmp_path / "20260604T-ml-wave1-acceptance-checklist.json"
    readiness_path = tmp_path / "20260604T-ml-wave2-ml1-readiness-probe.json"
    acceptance_path.write_text("{}", encoding="utf-8")
    readiness_path.write_text("{}", encoding="utf-8")

    validation_command = r"powershell -NoProfile -File docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml1_candidate_launcher.ps1"
    execute_command = validation_command + " -Execute"
    dataset_manifest = r"docs\benchmarks\runs\ml-prod-candidate-v1-dataset-manifest.json"
    data_root = r"D:\tamandua_ml_lab_data"
    acceptance = {
        "accepted_for_ml1": True,
        "blockers": [],
        "source": {
            "source_status_summary": {
                "manifest_publish_complete": True,
                "canonical_dataset_manifest_present": True,
                **_goal_evidence_snapshot(),
            }
        },
    }
    readiness = {
        "ready_for_ml1_candidate": True,
        "blockers": [],
        "configuration": {
            "dataset_manifest": dataset_manifest,
            "data_root": data_root,
        },
        "source": {
            "dataset_manifest_validation": "jsonschema+built-in",
            "source_status_summary": {
                "canonical_dataset_manifest_present": True,
                "manifest_publish_receipt_complete": True,
                "ml_local_training_readiness_ready": True,
                "data_root_outside_repo": True,
                "required_inputs_present": 6,
                "required_input_count": 6,
            },
        },
        "operator_sequence": [
            {"mode": "validation_only", "command": validation_command},
            {
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_TRAINING = '1'",
                "command": execute_command,
                "required_env": {"TAMANDUA_ML_DATA_ROOT": data_root, "TAMANDUA_ALLOW_ML_TRAINING": "1"},
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_TRAINING -ErrorAction SilentlyContinue",
            },
        ],
    }
    by_path = {acceptance_path: acceptance, readiness_path: readiness}
    monkeypatch.setattr(summary, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(summary, "load_json", lambda path: by_path[path])

    report = summary.build_report(
        report_id="test",
        acceptance_checklist_path=acceptance_path,
        ml1_readiness_path=readiness_path,
    )

    assert report["operator_decision"]["ready_for_ml1_candidate_go_no_go"] is True
    assert report["operator_decision"]["decision"] == "go_for_guarded_ml1_candidate"
    assert report["operator_decision"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_TRAINING"
    assert report["operator_decision"]["authorization_inputs_sha256"]
    assert set(report["source_artifact_hashes"]) == {"wave1_acceptance_checklist", "wave2_ml1_readiness"}
    assert report["source_artifact_hashes"]["wave1_acceptance_checklist"]["path"] == str(acceptance_path)
    assert report["source_artifact_hashes"]["wave1_acceptance_checklist"]["sha256"]
    assert report["source_artifact_hashes"]["wave2_ml1_readiness"]["path"] == str(readiness_path)
    assert report["source_artifact_hashes"]["wave2_ml1_readiness"]["sha256"]
    assert report["operator_sequence"][0]["mode"] == "validation_only"
    assert report["operator_sequence"][0]["required_env"] == {}
    assert report["operator_sequence"][1]["mode"] == "guarded_execute"
    assert report["operator_sequence"][1]["required_env"] == {
        "TAMANDUA_ML_DATA_ROOT": data_root,
        "TAMANDUA_ALLOW_ML_TRAINING": "1",
    }
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_TRAINING = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_TRAINING -ErrorAction SilentlyContinue"
    )
    assert report["source_status_summary"]["operator_guard_commands_preserved"] is True
    assert report["source_status_summary"]["validation_command_no_execute"] is True
    assert report["source_status_summary"]["execute_command_has_execute"] is True
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["blocker_count"] == 0
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert next(check for check in report["checks"] if check["name"] == "operator_guard_commands_preserved")["passed"] is True
