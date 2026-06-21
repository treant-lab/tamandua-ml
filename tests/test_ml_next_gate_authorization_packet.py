from __future__ import annotations

import sys
from pathlib import Path

import pytest

MONOREPO_ROOT = Path(__file__).resolve().parents[3]
IS_STANDALONE = not (MONOREPO_ROOT / "apps" / "tamandua_ml").exists()
ROOT = MONOREPO_ROOT if not IS_STANDALONE else Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts" if not IS_STANDALONE else ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_next_gate_authorization_packet as packet  # noqa: E402


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_authorizes_only_guarded_next_gate(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)
    master_path = tmp_path / "20260604T-ml-execution-master-handoff.json"
    brief_path = tmp_path / "20260604T-ml-wave1-operator-launch-brief.json"
    next_action_path = tmp_path / "20260604T-ml-prelab-next-action-validation.run.json"
    transcript_template_path = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
    goal_snapshot_path = tmp_path / "20260604T-ml-goal-snapshot.json"
    operator_roadmap_path = tmp_path / "ML_TRAINING_PIPELINE_ROADMAP.md"
    master_path.write_text("{}", encoding="utf-8")
    brief_path.write_text("{}", encoding="utf-8")
    next_action_path.write_text("{}", encoding="utf-8")
    transcript_template_path.write_text("{}", encoding="utf-8")
    goal_snapshot_path.write_text("{}", encoding="utf-8")
    operator_roadmap_path.write_text(
        "wave1_governed_acquisition\n"
        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION\n"
        "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH\n"
        "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD\n"
        "standalone model detection\n"
        "agent-side ONNX detection\n"
        "Tamandua platform replay detection\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(packet, "validate_contract", lambda *args: "built-in")
    missing_requirement_ids = [
        "wave1_governed_acquisition",
        "wave1_sanitized_manifest",
        "ml1_model_quality",
        "ml1_model_contract_and_card",
        "ml2_pytorch_onnx_parity",
        "ml3_agent_onnx_parity",
        "ml4_service_benchmark",
        "ml5_tamandua_replay",
        "ml6_cross_time_holdout",
    ]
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

    def fake_load_json(path: Path) -> dict:
        if path == master_path:
            return {
                "ready_for_lab_operator": True,
                "next_gate": {
                    "package_id": "ml_data_governed_acquisition",
                    "action_type": "launch_package",
                    "wave": 1,
                    "priority": 1,
                    "validation_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                    "execute_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "claim_boundary": "Governed acquisition only.",
                },
                "summary": {
                    "next_gate_package_id": "ml_data_governed_acquisition",
                    "next_gate_action_type": "launch_package",
                    "next_gate_validation_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                    "next_gate_execute_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                    "next_gate_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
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
                    "missing_requirement_ids": missing_requirement_ids,
                    "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
                    "wave1_pre_execution_transcript_contract_valid_before_run": False,
                    "wave1_pre_execution_transcript_contract_missing_before_run": True,
                    "wave1_acceptance_intake_transcript_contract_validation": "missing",
                    "wave1_acceptance_intake_transcript_contract_valid": False,
                    "wave1_transcript_contract_valid_for_manifest_publish": False,
                    "wave1_acquisition_transcript_guarded_run_command_packet_sha256": "",
                    "wave1_acquisition_transcript_stdout_sha256": "",
                    "wave1_acquisition_transcript_stderr_sha256": "",
                    "wave1_manifest_transcript_guarded_run_command_packet_sha256": "",
                    "wave1_manifest_transcript_stdout_sha256": "",
                    "wave1_manifest_transcript_stderr_sha256": "",
                    "wave1_transcript_hashes_match_between_receipts": True,
                    "benchmark_actionability_ready": True,
                    "benchmark_actionability_gap_count": 0,
                    "benchmark_actionability_validation_only": True,
                    "benchmark_standalone_detection_surface_covered": True,
                    "benchmark_agent_onnx_detection_surface_covered": True,
                    "benchmark_tamandua_detection_surface_covered": True,
                    "benchmark_detection_surface_contract_ready": True,
                    "next_gate_validation_run": str(next_action_path),
                    "next_gate_validation_run_ready": True,
                    "next_gate_validation_run_guard_absent": True,
                    "next_gate_validation_run_no_real_operation_evidence": True,
                },
                "goal_completion_audit": {
                    "evidence_status_summary": evidence_status_summary,
                    "next_unproven_requirement": next_unproven_requirement,
                },
            }
        if path == next_action_path:
            return {
                "mode": "validation_only",
                "returncode": 0,
                "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                "action": {
                    "package_id": "ml_data_governed_acquisition",
                    "action_type": "launch_package",
                    "wave": 1,
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                },
                "env_snapshot": {
                    "execute_guard_env": {
                        "name": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                        "present": False,
                    }
                },
                "validation_scope": {
                    "selected_package_id": "ml_data_governed_acquisition",
                    "selected_wave": 1,
                    "full_platform_sweep": False,
                },
                "platform_alignment": {
                    "checked": True,
                    "aligned": True,
                    "next_requirement_id": "wave1_governed_acquisition",
                    "expected_package_id": "ml_data_governed_acquisition",
                    "selected_package_id": "ml_data_governed_acquisition",
                },
                "safety_assertions": {
                    "command_validation_only": True,
                    "execute_guard_absent": True,
                    "selected_action_only": True,
                    "no_success_stderr": True,
                    "no_real_operation_evidence": True,
                    "guarded_command_printed": True,
                    "no_real_acquisition_evidence": True,
                    "guarded_would_run_command_printed": True,
                    "data_root_outside_repo": True,
                },
            }
        if path == transcript_template_path:
            return {
                "output_path": str(tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json"),
                "required_fields_sha256": "a" * 64,
                "template": {
                    "guarded_run_command_packet_ref": "docs\\benchmarks\\runs\\20260604T-ml-wave1-guarded-run-command-packet.json"
                },
                "capture_helper": {
                    "shell": "powershell",
                    "mode": "operator_copy_paste",
                    "commands": [f"command-{index}" for index in range(16)],
                    "requires_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "requires_vx_download_guard_unset": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                    "published_stdout_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt",
                    "published_stderr_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt",
                },
            }
        if path == goal_snapshot_path:
            return {
                "ready_for_completion_claim": False,
                "source_status_summary": {
                    "goal_complete": False,
                    "next_unproven_requirement_id": "wave1_governed_acquisition",
                    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "failed_checks": 0,
                },
            }
        return {
            "ready_for_operator": True,
            "source_status_summary": {
                "configuration_paths": {"data_root": "D:\\tamandua_ml_lab"},
                "ml_lab_standby_required_unset_guard_env": ["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"],
                "ml_lab_standby_enabled_guards": [],
            },
            "operator_sequence": [
                {
                    "step": 2,
                    "mode": "validation_only",
                    "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                    "required_env": {},
                    "claim_boundary": "Validation-only.",
                },
                {
                    "step": 3,
                    "mode": "execute",
                    "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
                    "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                    "required_env": {
                        "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
                    },
                    "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
                    "claim_boundary": "Guarded execute.",
                },
                {
                    "step": 4,
                    "mode": "post_acquisition_refresh",
                    "command": ".\\handoff\\wave_1_post_acquisition_refresh_launcher.ps1",
                    "required_env": {"TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab"},
                    "claim_boundary": "Refresh.",
                },
                {
                    "step": 5,
                    "mode": "post_acquisition_publish",
                    "guard_set_command": "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'",
                    "command": ".\\handoff\\wave_1_manifest_publish_launcher.ps1 -Execute",
                    "validation_command": ".\\handoff\\wave_1_manifest_publish_launcher.ps1",
                    "required_env": {
                        "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                        "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1",
                    },
                    "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue",
                    "claim_boundary": "Publish.",
                },
            ],
        }

    monkeypatch.setattr(packet, "load_json", fake_load_json)
    report = packet.build_report(
        report_id="test",
        master_handoff_path=master_path,
        operator_brief_path=brief_path,
        next_action_validation_run_path=next_action_path,
        transcript_template_path=transcript_template_path,
        goal_snapshot_path=goal_snapshot_path,
        operator_roadmap_path=operator_roadmap_path,
    )

    assert report["authorized_for_guarded_execution"] is True
    assert report["authorization"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["completion_state"] == "partial_evidence"
    assert report["source_status_summary"]["goal_missing_requirements"] == 9
    assert report["source_status_summary"]["goal_required_evidence_total"] == 16
    assert report["source_status_summary"]["goal_usable_required_evidence"] == 1
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["source_status_summary"]["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "missing"
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["source_status_summary"]["wave1_transcript_hashes_match_between_receipts"] is True
    assert report["source_status_summary"]["wave1_acquisition_transcript_stdout_sha256"] == ""
    assert report["source_status_summary"]["wave1_manifest_transcript_stdout_sha256"] == ""
    assert report["source_status_summary"]["evidence_status_summary"] == evidence_status_summary
    assert report["source_status_summary"]["next_unproven_requirement"] == next_unproven_requirement
    assert report["source_status_summary"]["failed_checks"] == 0
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["post_execution_sequence_steps"] == 3
    assert report["source_status_summary"]["source_aware_virusshare_fallback"] is False
    assert report["source_status_summary"]["effective_source_route"] == "malwarebazaar_governed_acquisition"
    assert report["source_status_summary"]["effective_source_auth_env"] == "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
    assert report["source_status_summary"]["virusshare_api_key_required"] is False
    assert report["source_status_summary"]["virusshare_fallback_blockers"] == []
    assert report["source_status_summary"]["manifest_publish_guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
    assert report["vx_policy"] == {
        "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "vx_archive_download_guard_present": False,
        "vx_download_authorized_by_this_packet": False,
        "vx_inventory_metadata_only": True,
        "vx_samples_allowed_in_training_splits": False,
        "vx_guard_must_remain_unset_for_wave1_acquisition": True,
    }
    assert report["source_status_summary"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["source_status_summary"]["vx_archive_download_guard_present"] is False
    assert report["source_status_summary"]["vx_download_authorized_by_this_packet"] is False
    assert report["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    assert any(check["name"] == "vx_download_not_authorized_by_wave1_packet" for check in report["checks"])
    assert report["source_status_summary"]["operator_launch_brief_guard_commands_preserved"] is True
    assert report["source_status_summary"]["next_action_validation_run_ready"] is True
    assert report["source_status_summary"]["next_action_validation_run_guard_absent"] is True
    assert report["source_status_summary"]["next_action_platform_alignment_checked"] is True
    assert report["source_status_summary"]["next_action_platform_alignment_aligned"] is True
    assert report["source_status_summary"]["next_action_platform_alignment_requirement"] == "wave1_governed_acquisition"
    assert report["source"]["transcript_template"] == str(transcript_template_path)
    assert report["source"]["transcript_template_validation"] == "built-in"
    assert report["source"]["goal_snapshot"] == str(goal_snapshot_path)
    assert report["source"]["goal_snapshot_validation"] == "built-in"
    assert report["source_artifact_hashes"]["goal_snapshot"]["path"] == str(goal_snapshot_path)
    assert report["source"]["operator_roadmap"] == str(operator_roadmap_path)
    assert report["source_artifact_hashes"]["operator_roadmap"]["path"] == str(operator_roadmap_path)
    assert any(check["name"] == "goal_snapshot_anchors_authorization" for check in report["checks"])
    assert any(check["name"] == "operator_roadmap_traceability_ready" for check in report["checks"])
    assert report["transcript_capture_contract"]["template_ref"] == str(transcript_template_path)
    assert report["transcript_capture_contract"]["capture_helper_shell"] == "powershell"
    assert report["transcript_capture_contract"]["capture_helper_mode"] == "operator_copy_paste"
    assert report["transcript_capture_contract"]["capture_helper_command_count"] == 16
    assert report["transcript_capture_contract"]["capture_helper_requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert (
        report["transcript_capture_contract"]["capture_helper_requires_vx_download_guard_unset"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["source_status_summary"]["transcript_template_ready"] is True
    assert report["source_status_summary"]["transcript_capture_helper_command_count"] == 16
    assert any(check["name"] == "transcript_capture_contract_ready" for check in report["checks"])
    assert any(
        check["name"] == "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence"
        for check in report["checks"]
    )
    assert report["operator_sequence"][0] == {
        "step": 1,
        "mode": "validation_only",
        "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
        "required_env": {},
        "claim_boundary": "Validation-only; does not set guards or execute acquisition.",
    }
    assert report["operator_sequence"][1]["mode"] == "guarded_execute"
    assert report["operator_sequence"][1]["required_env"] == {
        "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
    }
    assert report["operator_sequence"][1]["command"] == ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
    )
    assert report["post_execution_sequence"][0]["mode"] == "post_acquisition_refresh"
    assert report["post_execution_sequence"][0]["command"].endswith("wave_1_post_acquisition_refresh_launcher.ps1")
    assert report["post_execution_sequence"][1]["mode"] == "guarded_manifest_publish"
    assert report["post_execution_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'"
    assert report["post_execution_sequence"][1]["command"].endswith("wave_1_manifest_publish_launcher.ps1 -Execute")
    assert report["post_execution_sequence"][1]["required_env"] == {
        "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
        "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1",
    }
    assert report["post_execution_sequence"][2]["mode"] == "post_manifest_refresh"

    markdown = packet.render_markdown(report)
    assert "## Operator Sequence" in markdown
    assert "Run validation first without execution" in markdown
    assert ".\\handoff\\wave_1_real_acquisition_launcher.ps1\n```" in markdown
    assert "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'" in markdown
    assert ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute" in markdown
    assert "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue" in markdown
    assert "guard assignment is intentionally separate" in markdown
    assert "VX Underground remains metadata-only" in markdown
    assert "Transcript template:" in markdown
    assert "Goal snapshot:" in markdown
    assert "Operator roadmap:" in markdown
    assert "Use the transcript capture contract" in markdown
    assert "Use the operator roadmap" in markdown
    assert "## Post-Execution Continuation" in markdown
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in markdown
    assert "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'" in markdown
    assert "wave_1_manifest_publish_launcher.ps1 -Execute" in markdown


def test_render_markdown_for_env_remediation_hides_guarded_commands() -> None:
    report = {
        "metadata": {"report_id": "test-env-remediation"},
        "authorized_for_guarded_execution": False,
        "authorization": {
            "package_id": "ml_data_governed_acquisition",
            "action_type": "set_required_env",
            "validation_command": None,
            "execute_command": None,
            "execute_guard_env": None,
        },
        "vx_policy": {
            "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "vx_download_authorized_by_this_packet": False,
        },
        "source": {
            "transcript_template": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
            "goal_snapshot": "docs/benchmarks/runs/20260604T-ml-goal-snapshot.json",
            "operator_roadmap": "docs/benchmarks/ML_TRAINING_PIPELINE_ROADMAP.md",
            "next_action_validation_run": "docs/benchmarks/runs/20260620T2320Z-ml-next-action-secret-readiness.json",
            "next_action_validation_run_validation": "jsonschema+built-in",
            "transcript_template_validation": "jsonschema+built-in",
        },
        "transcript_capture_contract": {"capture_helper_command_count": 28},
        "source_status_summary": {
            "next_action_validation_run_ready": True,
            "next_action_validation_run_returncode": 0,
            "next_action_validation_run_guard_absent": True,
            "next_action_validation_run_no_real_operation_evidence": True,
        },
        "source_artifact_hashes": {},
        "checks": [],
    }

    markdown = packet.render_markdown(report)

    assert "No guarded execution is authorized by this packet." in markdown
    assert "Set `VIRUSSHARE_API_KEY` from the isolated lab secret store." in markdown
    assert "-Execute" not in markdown
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'" not in markdown
