from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_guarded_run_command_packet as packet  # noqa: E402


def _operator_sequence() -> list[dict]:
    return [
        {
            "step": 1,
            "mode": "validation_only",
            "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1",
            "required_env": {},
            "claim_boundary": "Validation-only; does not set guards or execute acquisition.",
        },
        {
            "step": 2,
            "mode": "guarded_execute",
            "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
            "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
            "required_env": {
                "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
            },
            "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
            "claim_boundary": "Guarded execution in the isolated malware lab only.",
        },
    ]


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
        "benchmark_standalone_detection_surface_covered": True,
        "benchmark_agent_onnx_detection_surface_covered": True,
        "benchmark_tamandua_detection_surface_covered": True,
        "benchmark_detection_surface_contract_ready": True,
        "goal_snapshot_anchor_check_passed": True,
        "transcript_contract_validation_before_run": "missing",
        "transcript_contract_valid_before_run": False,
        "transcript_contract_missing_before_run": True,
        "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
        "wave1_pre_execution_transcript_contract_valid_before_run": False,
        "wave1_pre_execution_transcript_contract_missing_before_run": True,
        "wave1_acceptance_intake_transcript_contract_validation": "missing",
        "wave1_acceptance_intake_transcript_contract_valid": False,
        "wave1_transcript_contract_valid_for_manifest_publish": False,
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


def _transcript_capture_contract() -> dict:
    return {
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


def test_build_report_marks_guarded_run_ready(monkeypatch, tmp_path: Path) -> None:
    paths = {
        "master": tmp_path / "20260604T-ml-execution-master-handoff.json",
        "auth": tmp_path / "20260604T-ml-next-gate-authorization-packet.json",
        "checklist": tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json",
        "preflight": tmp_path / "20260604T-ml-wave1-execution-environment-preflight.json",
        "operator": tmp_path / "20260604T-ml-wave1-operator-go-no-go-summary.json",
        "next_action": tmp_path / "20260604T-ml-prelab-next-action-validation.run.json",
        "readiness": tmp_path / "20260604T-ml-acquisition-readiness.json",
        "guard": tmp_path / "20260604T-ml-wave1-execute-guard-probe.json",
        "launcher": tmp_path / "wave_1_real_acquisition_launcher.ps1",
    }
    for path in paths.values():
        path.write_text("{}", encoding="utf-8")
    paths["launcher"].write_text(
        "if ($env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD) { throw 'Wave 1 acquisition keeps VX metadata-only' }\n",
        encoding="utf-8",
    )

    operator_sequence = _operator_sequence()
    data_root = tmp_path / "lab"
    master = {"ready_for_lab_operator": True}
    auth = {
        "authorized_for_guarded_execution": True,
        "transcript_capture_contract": _transcript_capture_contract(),
        "post_execution_sequence": [
            {
                "step": 1,
                "mode": "post_acquisition_refresh",
                "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_post_acquisition_refresh_launcher.ps1",
                "required_env": {"TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab"},
                "claim_boundary": "refresh",
            },
            {
                "step": 2,
                "mode": "guarded_manifest_publish",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'",
                "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_manifest_publish_launcher.ps1 -Execute",
                "required_env": {
                    "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                    "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1",
                },
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue",
                "claim_boundary": "publish",
            },
            {
                "step": 3,
                "mode": "post_manifest_refresh",
                "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_post_acquisition_refresh_launcher.ps1",
                "required_env": {"TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab"},
                "claim_boundary": "refresh after publish",
            },
        ],
    }
    checklist = {
        "ready_to_set_real_acquisition_guard": True,
        "transcript_capture_contract": _transcript_capture_contract(),
        "source_status_summary": {"goal_snapshot_anchor_check_passed": True},
    }
    vx_policy = {
        "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "vx_archive_download_guard_present": False,
        "vx_download_authorized_by_this_packet": False,
        "vx_inventory_metadata_only": True,
        "vx_samples_allowed_in_training_splits": False,
        "vx_guard_must_remain_unset_for_wave1_acquisition": True,
    }
    preflight = {
        "ready": True,
        "vx_policy": vx_policy,
        "data_root": {
            "configured": True,
            "raw": str(data_root),
            "resolved": str(data_root),
            "outside_repo": True,
        },
        "source_status_summary": {
            "data_root_outside_repo": True,
            "malware_bazaar_auth_key_env": "TAMANDUA_MALWAREBAZAAR_AUTH_KEY",
            "malware_bazaar_auth_key_present": True,
            "goal_snapshot_anchor_check_passed": True,
            "vx_archive_download_guard_absent": True,
            "vx_download_authorized_by_preflight": False,
            "transcript_contract_validation_before_run": "missing",
            "transcript_contract_valid_before_run": False,
            "transcript_contract_missing_before_run": True,
            "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
            "wave1_pre_execution_transcript_contract_valid_before_run": False,
            "wave1_pre_execution_transcript_contract_missing_before_run": True,
            "wave1_acceptance_intake_transcript_contract_validation": "missing",
            "wave1_acceptance_intake_transcript_contract_valid": False,
            "wave1_transcript_contract_valid_for_manifest_publish": False,
        },
    }
    operator = {
        "operator_decision": {"decision": "go_for_guarded_wave1_acquisition"},
        "operator_sequence": operator_sequence,
        "source_status_summary": {
            **_goal_evidence_snapshot(),
            "malware_bazaar_auth_key_env": "TAMANDUA_MALWAREBAZAAR_AUTH_KEY",
            "malware_bazaar_auth_key_present": True,
        },
    }
    next_action = {
        "mode": "validation_only",
        "returncode": 0,
        "safety_assertions": {
            "command_validation_only": True,
            "execute_guard_absent": True,
            "guarded_would_run_command_printed": True,
            "no_real_acquisition_evidence": True,
            "data_root_outside_repo": True,
        },
    }
    acquisition_readiness = {
        "passed": True,
        "source_status_summary": {
            "malware_bazaar_auth_key_env": "TAMANDUA_MALWAREBAZAAR_AUTH_KEY",
            "malware_bazaar_auth_key_present": True,
        },
    }
    execute_guard = {"passed": True}
    by_path = {
        paths["master"]: master,
        paths["auth"]: auth,
        paths["checklist"]: checklist,
        paths["preflight"]: preflight,
        paths["operator"]: operator,
        paths["next_action"]: next_action,
        paths["readiness"]: acquisition_readiness,
        paths["guard"]: execute_guard,
    }
    monkeypatch.setattr(packet, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(packet, "load_json", lambda path: by_path[path])

    report = packet.build_report(
        report_id="test",
        master_handoff_path=paths["master"],
        authorization_packet_path=paths["auth"],
        pre_execution_checklist_path=paths["checklist"],
        execution_environment_preflight_path=paths["preflight"],
        operator_go_no_go_summary_path=paths["operator"],
        next_action_run_path=paths["next_action"],
        acquisition_readiness_path=paths["readiness"],
        execute_guard_path=paths["guard"],
        repo_manifest_path=tmp_path / "ml-prod-candidate-v1-dataset-manifest.json",
        launcher_path=paths["launcher"],
    )

    assert report["ready_for_guarded_wave1_acquisition"] is True
    assert report["execution_blockers"] == []
    assert report["next_unblock_actions"] == []
    assert report["operator_commands"]["data_root_set_command"].startswith("$env:TAMANDUA_ML_DATA_ROOT = ")
    assert report["operator_commands"]["guard_set_separate"] is True
    assert report["operator_commands"]["execute_command_has_execute"] is True
    assert report["operator_commands"]["execute_command_inlines_guard"] is False
    assert report["post_execution_commands"]["post_acquisition_refresh_command"].endswith("wave_1_post_acquisition_refresh_launcher.ps1")
    assert report["post_execution_commands"]["manifest_publish_guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'"
    assert report["post_execution_commands"]["manifest_publish_command"].endswith("wave_1_manifest_publish_launcher.ps1 -Execute")
    assert report["post_execution_commands"]["manifest_publish_command_has_execute"] is True
    assert report["post_execution_commands"]["refresh_commands_have_execute"] is False
    assert report["post_execution_commands"]["manifest_publish_command_inlines_guard"] is False
    assert report["data_root"]["production_manifest_present"] is False
    assert report["repo_manifest"]["present"] is False
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["malware_bazaar_auth_key_present"] is True
    assert next(check for check in report["checks"] if check["name"] == "malware_bazaar_auth_key_present")[
        "passed"
    ] is True
    assert report["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["source_status_summary"]["post_execution_sequence_steps"] == 3
    assert report["source_status_summary"]["manifest_publish_guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
    assert report["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["source_status_summary"]["vx_archive_download_guard_must_be_unset"] is True
    assert report["source_status_summary"]["vx_download_authorized_by_command_packet"] is False
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    assert report["source_status_summary"]["transcript_capture_contract_ready"] is True
    assert report["source_status_summary"]["transcript_capture_helper_command_count"] == 26
    assert report["source_status_summary"]["transcript_capture_requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert (
        report["source_status_summary"]["transcript_capture_requires_vx_download_guard_unset"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["source_status_summary"]["transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "missing"
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert next(check for check in report["checks"] if check["name"] == "transcript_contract_missing_before_run")[
        "passed"
    ] is True
    assert next(
        check
        for check in report["checks"]
        if check["name"] == "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence"
    )["passed"] is True
    assert next(
        check for check in report["checks"] if check["name"] == "goal_snapshot_anchor_preserved_before_guard"
    )["passed"] is True
    assert report["transcript_capture_contract"] == _transcript_capture_contract()
    assert report["vx_policy"] == vx_policy
