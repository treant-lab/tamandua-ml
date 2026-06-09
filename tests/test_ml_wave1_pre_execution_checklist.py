from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_pre_execution_checklist as checklist  # noqa: E402


def test_build_report_marks_ready_before_guarded_acquisition(monkeypatch, tmp_path: Path) -> None:
    authorization_path = tmp_path / "20260604T-ml-next-gate-authorization-packet.json"
    intake_path = tmp_path / "20260604T-ml-wave1-lab-run-intake.json"
    authorization_path.write_text("{}", encoding="utf-8")
    intake_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(checklist, "validate_contract", lambda *args: "built-in")
    missing_requirement_ids = ["wave1_governed_acquisition", "wave1_sanitized_manifest"]
    evidence_status_summary = {
        "total_required_evidence": 16,
        "present_required_evidence": 4,
        "usable_required_evidence": 1,
        "missing_required_evidence": 12,
        "unusable_present_required_evidence": 3,
        "by_status": {"blocked_artifact": 3, "missing": 12, "usable": 1},
    }
    next_unproven_requirement = {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": ["manifest_publish_receipt_incomplete"],
        "required_evidence": ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"],
        "missing_or_unusable_evidence": ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"],
    }
    transcript_capture_contract = {
        "template_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "template_validation": "built-in",
        "transcript_output": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "required_fields_sha256": "b" * 64,
        "capture_helper_shell": "powershell",
        "capture_helper_mode": "operator_copy_paste",
        "capture_helper_command_count": 26,
        "capture_helper_requires_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "capture_helper_requires_vx_download_guard_unset": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "published_stdout_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt",
        "published_stderr_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt",
        "guarded_run_command_packet_ref": "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json",
    }

    def fake_load_json(path: Path) -> dict:
        if path == authorization_path:
            return {
                "authorized_for_guarded_execution": True,
                "checks": [
                    {
                        "name": "lab_guards_unset_before_authorization",
                        "passed": True,
                        "detail": (
                            '{"enabled": [], "required_unset": '
                            '["TAMANDUA_ALLOW_ML_REAL_ACQUISITION", "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH", '
                            '"TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"]}'
                        ),
                    },
                    {
                        "name": "goal_snapshot_anchors_authorization",
                        "passed": True,
                        "detail": "goal snapshot anchors authorization",
                    },
                ],
                "vx_policy": {
                    "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                    "vx_archive_download_guard_present": False,
                    "vx_download_authorized_by_this_packet": False,
                    "vx_inventory_metadata_only": True,
                    "vx_samples_allowed_in_training_splits": False,
                    "vx_guard_must_remain_unset_for_wave1_acquisition": True,
                },
                "transcript_capture_contract": transcript_capture_contract,
                "authorization": {
                    "validation_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                    "execute_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "authorization_inputs_sha256": "a" * 64,
                },
                "operator_sequence": [
                    {
                        "step": 1,
                        "mode": "validation_only",
                        "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                        "required_env": {},
                        "claim_boundary": "Validation-only; does not set guards or execute acquisition.",
                    },
                    {
                        "step": 2,
                        "mode": "guarded_execute",
                        "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
                        "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                        "required_env": {
                            "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                            "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
                        },
                        "guard_cleanup_command": (
                            "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
                        ),
                        "claim_boundary": "Guarded execution in the isolated malware lab only.",
                    },
                ],
                "source_status_summary": {
                    "lab_guards_unset": True,
                    "goal_complete": False,
                    "completion_state": "partial_evidence",
                    "goal_missing_requirements": 2,
                    "goal_required_evidence_total": 16,
                    "goal_present_required_evidence": 4,
                    "goal_usable_required_evidence": 1,
                    "goal_missing_required_evidence": 12,
                    "goal_unusable_present_required_evidence": 3,
                    "next_unproven_requirement_id": "wave1_governed_acquisition",
                    "next_unproven_requirement_phase": "01-wave1-manifest-publication",
                    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "missing_requirement_ids": missing_requirement_ids,
                    "evidence_status_summary": evidence_status_summary,
                    "next_unproven_requirement": next_unproven_requirement,
                    "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
                    "wave1_pre_execution_transcript_contract_valid_before_run": False,
                    "wave1_pre_execution_transcript_contract_missing_before_run": True,
                    "wave1_acceptance_intake_transcript_contract_validation": "missing",
                    "wave1_acceptance_intake_transcript_contract_valid": False,
                    "wave1_transcript_contract_valid_for_manifest_publish": False,
                    "benchmark_standalone_detection_surface_covered": True,
                    "benchmark_agent_onnx_detection_surface_covered": True,
                    "benchmark_tamandua_detection_surface_covered": True,
                    "benchmark_detection_surface_contract_ready": True,
                },
            }
        return {
            "ready_for_post_acquisition_refresh": False,
            "source": {
                "source_status_summary": {
                    "transcript_present": False,
                    "transcript_contract_validation": "missing",
                    "transcript_contract_valid": False,
                    "production_manifest_present": False,
                }
            },
        }

    monkeypatch.setattr(checklist, "load_json", fake_load_json)
    report = checklist.build_report(
        report_id="test",
        authorization_packet_path=authorization_path,
        lab_run_intake_path=intake_path,
    )

    assert report["ready_to_set_real_acquisition_guard"] is True
    assert report["source_status_summary"]["transcript_absent_before_run"] is True
    assert report["source_status_summary"]["transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "missing"
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["source_status_summary"]["production_manifest_absent_before_run"] is True
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["operator_sequence_ready"] is True
    assert report["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["source_status_summary"]["goal_missing_requirements"] == 2
    assert report["source_status_summary"]["goal_required_evidence_total"] == 16
    assert report["source_status_summary"]["goal_usable_required_evidence"] == 1
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["source_status_summary"]["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["source_status_summary"]["vx_guard_unset_before_real_acquisition"] is True
    assert report["source_status_summary"]["vx_download_authorized_by_this_checklist"] is False
    assert report["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    assert report["source_status_summary"]["transcript_capture_contract_ready_before_run"] is True
    assert report["source_status_summary"]["transcript_capture_helper_command_count"] == 26
    assert report["source_status_summary"]["transcript_capture_requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert (
        report["source_status_summary"]["transcript_capture_requires_vx_download_guard_unset"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["transcript_capture_contract"] == transcript_capture_contract
    assert report["source_status_summary"]["missing_requirement_ids"] == missing_requirement_ids
    assert report["source_status_summary"]["evidence_status_summary"] == evidence_status_summary
    assert report["source_status_summary"]["next_unproven_requirement"] == next_unproven_requirement
    assert report["authorization"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_present"] is False
    assert report["operator_sequence"][0]["mode"] == "validation_only"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"
    assert report["guard_preconditions"]["guard_to_set"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["guard_preconditions"]["enabled_guard_env"] == []
    assert report["guard_preconditions"]["all_required_guards_unset_before_run"] is True
    assert "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH" in report["guard_preconditions"]["required_unset_guard_env"]
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in report["guard_preconditions"]["required_unset_guard_env"]
    assert any(
        check["name"] == "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence"
        and check["passed"] is True
        for check in report["checks"]
    )
    assert any(
        check["name"] == "goal_snapshot_anchor_preserved_before_guard" and check["passed"] is True
        for check in report["checks"]
    )
