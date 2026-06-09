from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave2_ml2_ml3_operator_go_no_go_summary as summary  # noqa: E402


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


def test_build_report_marks_ml2_ml3_parity_go(monkeypatch, tmp_path: Path) -> None:
    acceptance_path = tmp_path / "20260604T-ml-wave1-acceptance-checklist.json"
    acceptance_path.write_text("{}", encoding="utf-8")
    readiness_path = tmp_path / "20260604T-ml-wave2-ml2-ml3-readiness-probe.json"
    readiness_path.write_text("{}", encoding="utf-8")

    validation_command = r"powershell -NoProfile -File docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml2_ml3_parity_launcher.ps1"
    execute_command = validation_command + " -Execute"
    readiness = {
        "ready_for_ml2_ml3_parity": True,
        "blockers": [],
        "configuration": {
            "ml1_report": r"docs\benchmarks\runs\ml-prod-candidate-v1-ml1.json",
            "onnx_model": r"docs\benchmarks\runs\ml-prod-candidate-v1-artifacts\malware_smell.onnx",
            "data_root": r"D:\tamandua_ml_lab_data",
        },
        "source": {
            "source_status_summary": {
                "wave2_ml1_ready_for_candidate": True,
                "wave2_ml1_lab_guard_proof_mismatch_count": 0,
                "wave2_ml1_ml_lab_standby_guards_unset": True,
                "ml1_benchmark_report_present": True,
                "candidate_onnx_model_present": True,
                "candidate_onnx_model_nonempty": True,
                "rustc_version": "rustc 1.88.0 (test)",
                "rustc_minimum_version": "1.88.0",
                "rustc_present_for_agent_onnx_parity": True,
                "rustc_meets_minimum_for_agent_onnx_parity": True,
                "ml2_ml3_launcher_exists": True,
                "data_root_outside_repo": True,
                "required_input_count": 5,
                "required_inputs_present": 5,
            }
        },
        "operator_sequence": [
            {"mode": "validation_only", "command": validation_command},
            {
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_PARITY = '1'",
                "command": execute_command,
                "required_env": {
                    "TAMANDUA_ML_DATA_ROOT": r"D:\tamandua_ml_lab_data",
                    "TAMANDUA_ALLOW_ML_PARITY": "1",
                },
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_PARITY -ErrorAction SilentlyContinue",
            },
        ],
    }
    monkeypatch.setattr(summary, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(summary, "load_json", lambda path: _acceptance() if "acceptance" in str(path) else readiness)

    report = summary.build_report(
        report_id="test",
        acceptance_checklist_path=acceptance_path,
        ml2_ml3_readiness_path=readiness_path,
    )

    assert report["operator_decision"]["ready_for_ml2_ml3_parity_go_no_go"] is True
    assert report["operator_decision"]["decision"] == "go_for_guarded_ml2_ml3_parity"
    assert report["operator_decision"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_PARITY"
    assert report["operator_decision"]["authorization_inputs_sha256"]
    assert set(report["source_artifact_hashes"]) == {"wave1_acceptance_checklist", "wave2_ml2_ml3_readiness"}
    assert report["source_artifact_hashes"]["wave1_acceptance_checklist"]["path"] == str(acceptance_path)
    assert report["source_artifact_hashes"]["wave1_acceptance_checklist"]["sha256"]
    assert report["source_artifact_hashes"]["wave2_ml2_ml3_readiness"]["path"] == str(readiness_path)
    assert report["source_artifact_hashes"]["wave2_ml2_ml3_readiness"]["sha256"]
    assert report["operator_sequence"][0]["mode"] == "validation_only"
    assert report["operator_sequence"][0]["required_env"] == {}
    assert report["operator_sequence"][1]["mode"] == "guarded_execute"
    assert report["operator_sequence"][1]["required_env"] == {
        "TAMANDUA_ML_DATA_ROOT": r"D:\tamandua_ml_lab_data",
        "TAMANDUA_ALLOW_ML_PARITY": "1",
    }
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_PARITY = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_PARITY -ErrorAction SilentlyContinue"
    )
    assert report["source_status_summary"]["operator_guard_commands_preserved"] is True
    assert report["source_status_summary"]["blocker_count"] == 0
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["source_status_summary"]["rustc_meets_minimum_for_agent_onnx_parity"] is True
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert next(check for check in report["checks"] if check["name"] == "agent_onnx_toolchain_ready")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "operator_sequence_ready")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "operator_guard_commands_preserved")["passed"] is True
