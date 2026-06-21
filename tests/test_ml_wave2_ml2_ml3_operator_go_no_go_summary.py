from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
if not (ROOT / "tools" / "detection_validation" / "validate_ml_contracts.py").exists():
    pytest.skip("monorepo detection-validation contracts are not present in the standalone ML mirror", allow_module_level=True)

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
    agent_smoke_path = tmp_path / "20260621T-ml3-agent-parity-with-win-template-local-inference.json"
    agent_smoke_path.write_text("{}", encoding="utf-8")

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
    agent_smoke = {
        "lane": "ML-3",
        "subject": {"version": "ml-smoke-fixture-v1"},
        "dataset": {
            "dataset_id": "ml-smoke-fixture-v1-ml3-agent-parity-fixture",
            "sample_counts": {"total": 6},
        },
        "metrics": {"verdict_agreement": 1.0, "confidence_delta_p95": 0.000027},
        "quality_gate": {"status": "pass"},
        "artifacts": [{"name": "win_template_ml_probe", "path": "docs/benchmarks/runs/20260621T-win-template-ml-probe-local-inference.json"}],
        "claim_boundary": (
            "ML-3 smoke agent-side evidence with WIN-TEMPLATE context. This proves Rust ONNX parity only "
            "against the frozen synthetic fixture."
        ),
    }
    agent_smoke["quality_gate"]["checks"] = [
        {
            "name": "win_template_ml_probe",
            "status": "pass",
            "details": (
                '{"inference_status": "completed", '
                '"false_positive_candidate_sample_ids": ["win_template_seeded_high_entropy_control"], '
                '"malicious_prediction_count_on_safe_fixtures": 1, '
                '"production_gate_impact": "no_go_for_detection_claims"}'
            ),
        }
    ]

    monkeypatch.setattr(summary, "validate_contract", lambda *args: "built-in")

    def fake_load_json(path: Path) -> dict:
        if path == acceptance_path:
            return _acceptance()
        if path == agent_smoke_path:
            return agent_smoke
        return readiness

    monkeypatch.setattr(summary, "load_json", fake_load_json)

    report = summary.build_report(
        report_id="test",
        acceptance_checklist_path=acceptance_path,
        ml2_ml3_readiness_path=readiness_path,
        agent_smoke_report_path=agent_smoke_path,
    )

    assert report["operator_decision"]["ready_for_ml2_ml3_parity_go_no_go"] is True
    assert report["operator_decision"]["decision"] == "go_for_guarded_ml2_ml3_parity"
    assert report["operator_decision"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_PARITY"
    assert report["operator_decision"]["authorization_inputs_sha256"]
    assert set(report["source_artifact_hashes"]) == {
        "wave1_acceptance_checklist",
        "wave2_ml2_ml3_readiness",
        "ml3_agent_smoke_report",
    }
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
    assert report["source_status_summary"]["agent_smoke_evidence_present"] is True
    assert report["source_status_summary"]["agent_smoke_evidence_valid"] is True
    assert report["source_status_summary"]["agent_smoke_evidence_quality_gate_passed"] is True
    assert report["source_status_summary"]["agent_smoke_evidence_win_template_attached"] is True
    assert report["source_status_summary"]["agent_smoke_evidence_unblocks_production"] is False
    assert report["agent_smoke_context"]["sample_count"] == 6
    assert report["agent_smoke_context"]["win_template_local_inference_status"] == "completed"
    assert report["agent_smoke_context"]["win_template_false_positive_candidate_count"] == 1
    assert report["agent_smoke_context"]["win_template_false_positive_candidate_sample_ids"] == [
        "win_template_seeded_high_entropy_control"
    ]
    assert report["agent_smoke_context"]["win_template_production_gate_impact"] == "no_go_for_detection_claims"
    assert report["agent_smoke_context"]["production_boundary_reason"].startswith("Smoke/WIN-TEMPLATE")
    assert next(check for check in report["checks"] if check["name"] == "agent_onnx_toolchain_ready")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "operator_sequence_ready")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "operator_guard_commands_preserved")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "agent_smoke_evidence_context_valid")["passed"] is True

    markdown = summary.render_markdown(report)
    assert "Agent smoke evidence present: `True`" in markdown
    assert "Agent smoke evidence unblocks production: `False`" in markdown
    assert "WIN-TEMPLATE attached: `True`" in markdown
