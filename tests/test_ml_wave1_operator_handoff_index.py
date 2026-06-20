import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_operator_handoff_index as handoff_index  # noqa: E402


def test_build_index_marks_current_operator_handoff_blocked_until_real_acquisition() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = handoff_index.build_index(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        execution_packet_consistency_path=runs / "20260604T-ml-wave1-execution-packet-consistency.json",
        lab_standby_readiness_path=runs / "20260604T-ml-lab-standby-readiness.json",
        local_training_readiness_path=runs / "20260604T-ml-local-training-readiness.json",
        lab_run_intake_path=runs / "20260604T-ml-wave1-lab-run-intake.json",
        lab_transcript_template_path=runs / "20260604T-ml-wave1-real-acquisition-transcript.template.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=runs / "20260604T-ml-wave1-manifest-publish-receipt.json",
        unblock_queue_path=runs / "20260604T-ml-unblock-queue.json",
        acceptance_checklist_path=runs / "20260604T-ml-wave1-acceptance-checklist.json",
    )

    assert report["safe_for_operator"] is True
    assert report["blockers"] == []
    assert "post_run_receipts_not_waiting_for_real_evidence" not in report["blockers"]
    assert report["summary"]["first_unblock_id"] == "ml-unblock-001"
    assert report["summary"]["first_unblock_target"] == "ml_data_governed_acquisition"
    assert report["summary"]["intake_ready_for_post_acquisition_refresh"] is False
    assert report["summary"]["intake_transcript_contract_validation"] in {"missing", "failed"}
    assert report["summary"]["intake_transcript_contract_valid"] is False
    assert report["summary"]["pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["summary"]["pre_execution_transcript_contract_valid_before_run"] is False
    assert report["summary"]["pre_execution_transcript_contract_missing_before_run"] is True
    assert report["summary"]["acceptance_intake_transcript_contract_validation"] in {"missing", "failed"}
    assert report["summary"]["acceptance_intake_transcript_contract_valid"] is False
    assert report["summary"]["transcript_contract_valid_for_manifest_publish"] is False
    assert report["summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["summary"]["wave1_acceptance_intake_transcript_contract_validation"] in {"missing", "failed"}
    assert report["summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["summary"]["transcript_hashes_match_between_receipts"] is True
    assert report["summary"]["acquisition_transcript_stdout_sha256"] == ""
    assert report["summary"]["manifest_transcript_stdout_sha256"] == ""
    assert report["summary"]["ml_lab_standby_readiness_ready"] is True
    assert report["summary"]["ml_local_training_readiness_ready"] is True
    assert report["source"]["source_unblock_queue_summary"]["queue_items"] == 13
    assert "ml-unblock-001" in report["source"]["source_unblock_queue_summary"]["queue_item_ids"]
    assert report["source_status_summary"]["safe_for_operator"] is True
    assert report["source_status_summary"]["queue_items"] == 13
    assert report["source_status_summary"]["first_unblock_target"] == "ml_data_governed_acquisition"
    assert report["source"]["source_packet_consistency_summary"]["consistent"] is True
    assert report["source"]["source_packet_consistency_summary"]["check_count"] == 17
    assert report["source"]["source_packet_consistency_summary"]["next_action_safety_assertions_passed"] is True
    assert report["source"]["source_packet_consistency_summary"]["lab_standby_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_packet_consistency_summary"]["ml_lab_standby_guards_unset"] is True
    assert report["source_status_summary"]["packet_consistency_check_count"] == 17
    assert report["source_status_summary"]["packet_consistency_next_action_safety_mismatch_count"] == 0
    assert report["source_status_summary"]["packet_consistency_next_action_safety_assertions_passed"] is True
    assert report["source_status_summary"]["packet_consistency_lab_standby_guard_proof_mismatch_count"] == 0
    assert report["source_status_summary"]["packet_consistency_ml_lab_standby_guards_unset"] is True
    assert report["source_status_summary"]["packet_consistency_failed_checks"] == 0
    assert report["source_status_summary"]["packet_consistency_command_mismatch_count"] == 0
    assert report["source_status_summary"]["packet_consistency_hash_mismatch_count"] == 0
    assert report["source_status_summary"]["ml_lab_standby_readiness_validated"] is True
    assert report["source_status_summary"]["ml_local_training_readiness_validated"] is True
    assert report["source_status_summary"]["acquisition_receipt_validated"] is True
    assert report["source_status_summary"]["manifest_publish_receipt_validated"] is True
    assert report["source_status_summary"]["ml_lab_standby_readiness_ready"] is True
    assert report["source_status_summary"]["ml_local_training_readiness_ready"] is True
    assert report["source_status_summary"]["intake_transcript_contract_validation"] in {"missing", "failed"}
    assert report["source_status_summary"]["intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["acceptance_intake_transcript_contract_validation"] in {"missing", "failed"}
    assert report["source_status_summary"]["acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["transcript_contract_valid_for_manifest_publish"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] in {"missing", "failed"}
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["source_status_summary"]["transcript_hashes_match_between_receipts"] is True
    assert report["source_status_summary"]["acquisition_transcript_stdout_sha256"] == ""
    assert report["source_status_summary"]["manifest_transcript_stdout_sha256"] == ""
    assert report["source_status_summary"]["acquisition_receipt_ready_for_manifest_publish"] is False
    assert report["source_status_summary"]["manifest_publish_complete"] is False
    assert report["source_status_summary"]["post_run_receipts_wait_for_real_evidence"] is True
    assert (
        "missing_wave1_acquisition_transcript" in report["source_status_summary"]["acquisition_receipt_blockers"]
        or "wave1_acquisition_transcript_invalid" in report["source_status_summary"]["acquisition_receipt_blockers"]
    )
    assert (
        "missing_wave1_acquisition_transcript" in report["source_status_summary"]["manifest_publish_receipt_blockers"]
        or "wave1_acquisition_transcript_invalid" in report["source_status_summary"]["manifest_publish_receipt_blockers"]
    )
    assert report["summary"]["post_run_receipts_wait_for_real_evidence"] is True
    assert report["source_status_summary"]["packet_consistency_operator_sequence_modes_sha256"] == (
        report["source"]["source_packet_consistency_summary"]["operator_sequence_modes_sha256"]
    )
    assert report["source_status_summary"]["packet_consistency_operator_commands_by_mode_sha256"] == (
        report["source"]["source_packet_consistency_summary"]["operator_commands_by_mode_sha256"]
    )
    assert report["source_status_summary"]["operator_path_exact"] is True
    assert report["source_status_summary"]["execution_packet_operator_sequence_preserved"] is True
    assert report["source_status_summary"]["execution_packet_operator_sequence_step_count"] == 5
    assert report["summary"]["execution_packet_operator_sequence_steps"] == 5
    assert [step["mode"] for step in report["execution_packet_operator_sequence"]] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "post_acquisition_refresh",
        "post_acquisition_publish",
    ]
    assert report["source_status_summary"]["operator_path_steps"] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "transcript",
        "post_acquisition_refresh",
        "post_acquisition_publish",
        "post_manifest_refresh",
    ]
    assert report["operator_path"][-2]["step"] == "post_acquisition_publish"
    assert report["operator_path"][-2]["artifact"].endswith("20260604T-ml-wave1-manifest-publish-receipt.json")
    assert "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'" in report["operator_path"][-2]["claim_boundary"]
    assert report["operator_path"][-1]["step"] == "post_manifest_refresh"
    assert report["operator_path"][-1]["artifact"].endswith("20260604T-ml-wave1-acceptance-checklist.json")
    assert report["operator_path"][-1]["required_before"] == "ml1_candidate_training"
    assert report["source_status_summary"]["operator_path_step_count"] == 7
    assert report["summary"]["operator_path_steps"] == 7
    assert report["summary"]["transcript_capture_contract_ready"] is True
    assert report["summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["transcript_capture_contract"]["required_before"] == "post_acquisition_refresh"
    assert report["transcript_capture_contract"]["output_path"].endswith("20260604T-ml-wave1-real-acquisition-transcript.json")
    assert report["transcript_capture_contract"]["hash_verification"]["required_file_hash_fields"] == [
        "guarded_run_command_packet_sha256",
        "launcher_sha256",
        "stderr_sha256",
        "stdout_sha256",
    ]
    assert report["source_status_summary"]["transcript_capture_contract_ready"] is True
    assert report["source_status_summary"]["transcript_capture_hash_command_count"] == 6
    assert report["source_status_summary"]["transcript_capture_log_policy_sanitized"] is True
    assert report["source_status_summary"]["transcript_capture_hashes_cover_sanitized_logs"] is True
    assert report["transcript_capture_contract"]["capture_helper"]["shell"] == "powershell"
    assert report["transcript_capture_contract"]["capture_helper"]["mode"] == "operator_copy_paste"
    assert report["transcript_capture_contract"]["capture_helper"]["requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["transcript_capture_contract"]["capture_helper"]["requires_vx_download_guard_unset"] == (
        "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["transcript_capture_contract"]["capture_helper"]["command_count"] >= 12
    assert report["source_status_summary"]["transcript_capture_helper_shell"] == "powershell"
    assert report["source_status_summary"]["transcript_capture_helper_requires_vx_download_guard_unset"] == (
        "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_present"] is False
    assert report["vx_policy"]["vx_download_authorized_by_this_packet"] is False
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_allowed_in_training_splits"] is False
    assert report["source_status_summary"]["guarded_run_command_packet_schema_validated"] is True
    assert report["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["source_status_summary"]["guarded_packet_vx_archive_download_guard_env"] == (
        "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["source_status_summary"]["guarded_packet_vx_download_authorized"] is False
    assert report["source_status_summary"]["guarded_packet_vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["guarded_packet_vx_samples_allowed_in_training_splits"] is False
    assert report["summary"]["guarded_packet_vx_inventory_metadata_only"] is True
    assert report["summary"]["guarded_packet_vx_samples_allowed_in_training_splits"] is False
    assert report["source_status_summary"]["check_count"] == 23
    assert report["source_status_summary"]["passed_checks"] == 23
    assert report["source_status_summary"]["failed_checks"] == 0
    assert report["source_status_summary"]["blocker_count"] == 0
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    markdown = handoff_index.render_markdown(report)
    assert "production validation pending" in markdown


def test_build_index_rejects_unexpected_first_unblock_target(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    queue = copy.deepcopy(json.loads((runs / "20260604T-ml-unblock-queue.json").read_text(encoding="utf-8")))
    queue["items"][0]["target"] = "some_other_dependency"
    queue["items"][0]["blocker"] = "dependency_not_evidence:some_other_dependency:ready"
    queue["items"][0]["resolution_plan"]["command_source_package_id"] = "some_other_dependency"
    drifted_queue = tmp_path / "20260604T-ml-unblock-queue.json"
    drifted_queue.write_text(json.dumps(queue), encoding="utf-8")

    report = handoff_index.build_index(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        execution_packet_consistency_path=runs / "20260604T-ml-wave1-execution-packet-consistency.json",
        lab_standby_readiness_path=runs / "20260604T-ml-lab-standby-readiness.json",
        local_training_readiness_path=runs / "20260604T-ml-local-training-readiness.json",
        lab_run_intake_path=runs / "20260604T-ml-wave1-lab-run-intake.json",
        lab_transcript_template_path=runs / "20260604T-ml-wave1-real-acquisition-transcript.template.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=runs / "20260604T-ml-wave1-manifest-publish-receipt.json",
        unblock_queue_path=drifted_queue,
        acceptance_checklist_path=runs / "20260604T-ml-wave1-acceptance-checklist.json",
    )

    assert report["safe_for_operator"] is False
    assert "first_unblock_not_governed_acquisition" in report["blockers"]
    assert report["source_status_summary"]["safe_for_operator"] is False
    assert report["source_status_summary"]["first_unblock_target"] == "some_other_dependency"
    assert report["source_status_summary"]["failed_checks"] == 1
    assert report["source_status_summary"]["blocker_count"] == 1
