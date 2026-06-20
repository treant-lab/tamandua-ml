from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_operator_go_no_go_summary as summary  # noqa: E402


def _operator_sequence() -> list[dict]:
    return [
        {
            "step": 1,
            "mode": "validation_only",
            "command": "docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1",
            "required_env": {},
            "claim_boundary": "Validation-only; does not set guards or execute acquisition.",
        },
        {
            "step": 2,
            "mode": "guarded_execute",
            "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
            "command": "docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
            "required_env": {"TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1"},
            "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
            "claim_boundary": "Guarded execution in the isolated malware lab only.",
        },
    ]


def _goal_evidence_snapshot() -> dict:
    return {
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


def _wave1_transcript_state() -> dict:
    return {
        "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
        "wave1_pre_execution_transcript_contract_valid_before_run": False,
        "wave1_pre_execution_transcript_contract_missing_before_run": True,
        "wave1_acceptance_intake_transcript_contract_validation": "missing",
        "wave1_acceptance_intake_transcript_contract_valid": False,
        "wave1_transcript_contract_valid_for_manifest_publish": False,
    }


def test_build_report_marks_operator_go(monkeypatch, tmp_path: Path) -> None:
    paths = {
        "master": tmp_path / "20260604T-ml-execution-master-handoff.json",
        "auth": tmp_path / "20260604T-ml-next-gate-authorization-packet.json",
        "checklist": tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json",
        "preflight": tmp_path / "20260604T-ml-wave1-execution-environment-preflight.json",
        "execute_guard": tmp_path / "20260604T-ml-wave1-execute-guard-probe.json",
        "validation_drift": tmp_path / "20260604T-ml-wave1-validation-only-guard-drift-probe.json",
        "extra_guard_drift": tmp_path / "20260604T-ml-wave1-guarded-extra-guard-drift-probe.json",
    }
    for path in paths.values():
        path.write_text("{}", encoding="utf-8")

    master = {
        "ready_for_lab_operator": True,
        "next_gate": {
            "package_id": "ml_data_governed_acquisition",
            "validation_command": "docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1",
            "execute_command": "docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        },
        "summary": {
            "goal_complete": False,
            "completion_state": "partial_evidence",
            "missing_requirement_ids": [
                "wave1_governed_acquisition",
                "wave1_sanitized_manifest",
                "ml1_model_quality",
                "ml1_model_contract_and_card",
                "ml2_pytorch_onnx_parity",
                "ml3_agent_onnx_parity",
                "ml4_service_benchmark",
                "ml5_tamandua_replay",
                "ml6_cross_time_holdout",
            ],
        },
    }
    operator_sequence = _operator_sequence()
    auth = {
        "authorized_for_guarded_execution": True,
        "authorization": master["next_gate"],
        "operator_sequence": operator_sequence,
        "source_status_summary": {
            "authorized_for_guarded_execution": True,
            "benchmark_standalone_detection_surface_covered": True,
            "benchmark_agent_onnx_detection_surface_covered": True,
            "benchmark_tamandua_detection_surface_covered": True,
            "benchmark_detection_surface_contract_ready": True,
        },
    }
    checklist = {
        "ready_to_set_real_acquisition_guard": True,
        "operator_sequence": operator_sequence,
        "source_status_summary": {
            "ready_to_set_real_acquisition_guard": True,
            "operator_sequence_ready": True,
            "goal_snapshot_anchor_check_passed": True,
            "goal_complete": False,
            "transcript_contract_validation_before_run": "missing",
            "transcript_contract_valid_before_run": False,
            "transcript_contract_missing_before_run": True,
            **_wave1_transcript_state(),
            **_goal_evidence_snapshot(),
        },
        "guard_preconditions": {
            "guard_to_set": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "enabled_guard_env": [],
        },
    }
    preflight = {
        "ready": True,
        "operator_sequence": operator_sequence,
        "data_root": {"resolved": str(tmp_path / "data")},
        "guard_policy": {"enabled_guard_env": []},
        "vx_policy": {
            "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "vx_archive_download_guard_present": False,
            "vx_download_authorized_by_this_packet": False,
            "vx_inventory_metadata_only": True,
            "vx_samples_allowed_in_training_splits": False,
            "vx_guard_must_remain_unset_for_wave1_acquisition": True,
        },
        "source_status_summary": {
            "data_root_configured": True,
            "data_root_outside_repo": True,
            "malware_bazaar_auth_key_env": "TAMANDUA_MALWAREBAZAAR_AUTH_KEY",
            "malware_bazaar_auth_key_present": True,
            "operator_sequence_ready": True,
            "guard_state_matches_mode": True,
            "goal_snapshot_anchor_check_passed": True,
            "goal_complete": False,
            "transcript_contract_validation_before_run": "missing",
            "transcript_contract_valid_before_run": False,
            "transcript_contract_missing_before_run": True,
            **_wave1_transcript_state(),
            **_goal_evidence_snapshot(),
        },
    }
    validation_drift = {
        "passed": True,
        "source_status_summary": {
            "guard_drift_rejected": True,
            "real_acquisition_not_started": True,
        },
    }
    execute_guard = {
        "passed": True,
        "source_status_summary": {
            "execute_rejected_without_guard": True,
            "direct_cli_rejected_without_guard": True,
            "production_manifest_absent_after_rejection": True,
            "canonical_dataset_manifest_absent_after_rejection": True,
        },
    }
    extra_guard_drift = {
        "passed": True,
        "source_status_summary": {
            "extra_guard_drift_rejected": True,
            "real_acquisition_not_started": True,
        },
    }
    by_path = {
        paths["master"]: master,
        paths["auth"]: auth,
        paths["checklist"]: checklist,
        paths["preflight"]: preflight,
        paths["execute_guard"]: execute_guard,
        paths["validation_drift"]: validation_drift,
        paths["extra_guard_drift"]: extra_guard_drift,
    }
    monkeypatch.setattr(summary, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(summary, "load_json", lambda path: by_path[path])

    report = summary.build_report(
        report_id="test",
        master_handoff_path=paths["master"],
        authorization_packet_path=paths["auth"],
        pre_execution_checklist_path=paths["checklist"],
        execution_environment_preflight_path=paths["preflight"],
        execute_guard_probe_path=paths["execute_guard"],
        validation_only_guard_drift_probe_path=paths["validation_drift"],
        guarded_extra_guard_drift_probe_path=paths["extra_guard_drift"],
    )

    assert report["operator_decision"]["ready_for_operator_go_no_go"] is True
    assert report["operator_decision"]["decision"] == "go_for_guarded_wave1_acquisition"
    assert report["operator_decision"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["operator_sequence_ready"] is True
    assert report["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["operator_sequence"] == operator_sequence
    assert report["source_status_summary"]["enabled_guards_before_authorization"] == 0
    assert report["source_status_summary"]["transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["malware_bazaar_auth_key_present"] is True
    assert next(check for check in report["checks"] if check["name"] == "malware_bazaar_auth_key_present")[
        "passed"
    ] is True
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
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_download_authorized_by_this_packet"] is False
    assert report["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    assert next(check for check in report["checks"] if check["name"] == "vx_policy_metadata_only_boundary")["passed"] is True
    assert report["source_status_summary"]["execute_guard_launcher_rejected_without_guard"] is True
    assert report["source_status_summary"]["execute_guard_direct_cli_rejected_without_guard"] is True
    assert next(
        check for check in report["checks"] if check["name"] == "execute_guard_probe_rejects_launcher_and_direct_cli"
    )["passed"] is True
    assert report["source_status_summary"]["missing_requirement_count"] == 9
    assert report["source_status_summary"]["goal_usable_required_evidence"] == 1
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
