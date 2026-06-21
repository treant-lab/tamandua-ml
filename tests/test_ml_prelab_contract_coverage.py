from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_prelab_contract_coverage as coverage  # noqa: E402


def test_build_report_marks_current_prelab_complete() -> None:
    report = coverage.build_report(
        report_id="test",
        validator_path=ROOT / "tools" / "detection_validation" / "validate_ml_contracts.py",
        prelab_path=ROOT
        / "docs"
        / "benchmarks"
        / "runs"
        / "20260604T-ml-execution-plan.handoff"
        / "ml_prelab_validation_launcher.ps1",
    )

    assert report["complete"] is True
    assert report["summary"]["unexpected_missing"] == 0
    assert report["summary"]["missing_validator_invariants"] == 0
    assert report["summary"]["validator_args"] == 85
    assert report["summary"]["covered_args"] == 81
    assert report["summary"]["required_invariant_terms"] == 268
    assert report["missing_validator_invariants"] == []
    assert report["source"]["source_contract_argument_summary"]["validator_args"] == report["summary"]["validator_args"]
    assert report["source"]["source_validator_invariant_summary"]["missing_invariant_terms"] == 0
    assert "operator_sequence_modes_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "operator_sequence_steps" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "operator_sequence_ready" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "execution_packet_operator_sequence" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "execution_packet_operator_sequence_modes" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "execution_packet_operator_sequence_step_count"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "execution_packet_operator_sequence_preserved"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "guard_set_command" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guard_cleanup_command" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "TAMANDUA_ALLOW_ML_TRAINING" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "inline training guard assignment" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "TAMANDUA_ALLOW_ML_PARITY" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "inline parity guard assignment" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "TAMANDUA_ALLOW_ML_SERVICE_BENCH" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "inline service benchmark guard assignment" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "inline pipeline replay guard assignment" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "TAMANDUA_ALLOW_ML_HOLDOUT" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "inline holdout guard assignment" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "packet_operator_hashes_match_sources" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "authorized_acquisition" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "authorized_acquisition_mismatch_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "packet_authorized_acquisition_mismatch" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "publish_command_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "metadata_sha256_required" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "metadata_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "metadata_size_bytes" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "safe_command_fingerprints" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "claim_safe_command_fingerprints" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "handoff_safe_command_fingerprints" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "benchmark_handoff_command_fingerprints"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "critical_path_validation_command_sha256"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "benchmark_unblock_validation_command_sha256"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "unblock_validation_command_sha256"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "orphan_handoff_files" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "status_preserves_handoff_coverage"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "acquisition_command_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "stdout_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "stderr_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "published_logs_are_sanitized" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "hashes_cover_published_sanitized_logs"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "sanitization_rules_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "safety_assertions" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "command_validation_only" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "execute_guard_absent" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guarded_would_run_command_printed" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "data_root_outside_repo" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "items_without_command_exposure" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "queue_items_blocked_without_command_exposure" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "handoffs_preserve_blocked_no_command_counts" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "status_preserves_blocked_no_command_counts" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "validation_commands_preserved" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "validation_only_command_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guarded_execute_command_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guarded_required_env_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "command_guard_boundary_preserved" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "inventory_role" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "used_in_training" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "raw_archives_in_repo" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "archive_extraction_performed" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "endpoint_exposed" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "required_unset_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml_execution_guards_unset" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml_lab_standby_guards_unset" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml_lab_standby_required_unset_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml_lab_standby_enabled_guards" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "packet_lab_standby_guard_proof_matches_operator_brief" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "lab_standby_guard_proof_mismatch_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "wave1_packet_consistency_lab_standby_guard_proof_mismatch_count"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "wave1_packet_consistency_ml_lab_standby_guards_unset"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "ml_execution_master_handoff_lab_guard_proof_mismatch_count"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "ml_execution_master_handoff_ml_lab_standby_guards_unset"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "wave1_operator_path_steps" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_operator_path_step_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_operator_publish_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "operator_subsequence" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "usable" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "evidence_usable_for_goal" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "completion_state" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "completion_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "completion_requirements" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "goal_ready" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "MLGoalSnapshot" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_completion_claim" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "mismatched_snapshot_fields" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "shared_snapshot_matches_master" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "platform_completion_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "platform_requirement_ids" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "platform_requirement_ids_match" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "platform_status" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "platform_blockers" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "missing_requirement_ids" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "missing_required_evidence_refs"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "missing_required_evidence_by_requirement"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "next_gate_validation_command" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "next_gate_execute_command" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "next_gate_execute_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "authorization_inputs_sha256" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "authorized_for_guarded_execution" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "validation_command_no_execute" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "publish_command_has_execute" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "execute_command_has_execute" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "lab_guards_unset" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_to_set_real_acquisition_guard" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "transcript_absent_before_run" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "production_manifest_absent_before_run" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "post_acquisition_not_started" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "lab_guards_unset_before_run" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_pre_execution_checklist" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "current_source_artifacts" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guard_preconditions" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_execution_environment_preflight" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "data_root_configured" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guard_state_matches_mode" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "env:TAMANDUA_ML_DATA_ROOT_exists" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "env:TAMANDUA_ML_DATA_ROOT_writable" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "env:TAMANDUA_ML_DATA_ROOT_free_space_gb"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "$dataRootFreeSpaceGb -ge 50" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD_unset"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION_ready_for_execute"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "expected_enabled_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "prohibited_enabled_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_validation_only_guard_drift_probe" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "guard_drift_rejected" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "real_acquisition_not_started" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "would_run_command_not_printed" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_guarded_extra_guard_drift_probe" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "extra_guard_drift_rejected" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "preflight_reported_blocked" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_operator_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_operator_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave2_ml1_operator_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_ml1_candidate_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "go_for_guarded_ml1_candidate" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave2_ml2_ml3_operator_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_ml2_ml3_parity_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "go_for_guarded_ml2_ml3_parity" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml3_agent_parity_report.py" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml_agent_onnx_parity" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml-prod-candidate-v1-ml3-agent-parity-results.json" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml-prod-candidate-v1-ml3-agent-parity.json" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ML-3 agent parity report is not pass" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "rustc_minimum_version" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "rustc_meets_minimum_for_agent_onnx_parity" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "rustc_below_minimum_for_agent_onnx_parity" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "agent_onnx_toolchain_ready" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave2_ml4_operator_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_ml4_service_benchmark_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "go_for_guarded_ml4_service_benchmark" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave3_ml5_operator_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_ml5_pipeline_replay_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "go_for_guarded_ml5_pipeline_replay" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave3_ml6_operator_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_ml6_holdout_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "go_for_guarded_ml6_holdout" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "required_cutoff_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml1_candidate_ready_for_holdout" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "holdout_cutoff_ready" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "holdout_inputs_ready" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "holdout_lab_environment_ready" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "required_artifacts.onnx_model.path" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "ml-prod-candidate-v1-artifacts/malware_smell.onnx"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "candidate_ml2_report" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "operator_decision" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "enabled_guards_before_authorization" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "no_execution_claim_boundary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wave1_post_acquisition_go_no_go_summary" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ready_for_manifest_publish_go_no_go" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "go_for_guarded_manifest_publish" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "publish_guard_env" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "manifest_not_already_published" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "canonical_manifest_raw_samples_not_in_git"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "canonical_manifest_raw_sample_storage_external"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "canonical_manifest_storage_refs_match_expected_layout"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "canonical_dataset_manifest_sha256_matches_publish_receipt"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "validation_only_not_evidence" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "blocked_artifact" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "metadata_only" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "coordination_only" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "claim_evidence_usability_match" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "lane_evidence_usable_for_goal" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "current_evidence_usable_for_goal" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "lane_evidence_usability_match" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "evidence_item_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "handoff_evidence_items_match_critical_path" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "evidence_mismatches" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "critical_path_evidence_item_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "critical_path_evidence_usable_for_goal" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "handoff_evidence_usable_for_goal" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "resolution_contract" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "required_resolution_fragments_by_package"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert "resolution_plan" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "resolution_plan_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "resolution_command_available_count" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "steps_with_resolution_command" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "contract_dry_run" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "fixture_only" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "template_only" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "PLACEHOLDER_RE" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "pipeline_trace_ref" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "agent_parity_report_ref" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "ml_service_report_ref" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "non-placeholder evidence reference" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "placeholders are forbidden" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "candidate_required_artifact" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "production_evidence" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "invalid_content" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "smoke_artifact" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "empty_dataset" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "wrong_lane" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert "quality_gate_not_pass" in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    assert (
        "wave2_ml1_lab_guard_proof_mismatch_count"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "wave2_ml1_ml_lab_standby_guards_unset"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "wave2_ml2_ml3_lab_guard_proof_mismatch_count"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "wave2_ml2_ml3_ml_lab_standby_guards_unset"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "wave2_ml4_lab_guard_proof_mismatch_count"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert (
        "wave2_ml4_ml_lab_standby_guards_unset"
        in report["source"]["source_validator_invariant_summary"]["covered_invariant_term_names"]
    )
    assert report["source"]["source_status_summary"]["complete"] is True
    assert report["source"]["source_next_action_receipt_summary"]["canonical_receipt"].endswith(
        "20260604T-ml-prelab-next-action-validation.run.json"
    )
    assert report["source"]["source_next_action_receipt_summary"]["canonical_receipt_exists"] is True
    assert report["source"]["source_next_action_receipt_summary"]["active_refs_to_canonical_receipt"] > 0
    assert report["source"]["source_next_action_receipt_summary"]["active_refs_to_historical_receipts"] == 0
    assert report["source"]["source_next_action_receipt_summary"]["passed"] is True
    assert report["source"]["source_status_summary"]["next_action_receipt_audit_passed"] is True
    assert report["summary"]["next_action_receipt_audit_passed"] is True
    assert report["source"]["source_status_summary"]["argument_count"] == report["summary"]["validator_args"]
    assert report["source"]["source_status_summary"]["covered_args"] == report["summary"]["covered_args"]
    assert report["source"]["source_status_summary"]["unexpected_missing"] == 0
    assert "--agent-parity-fixture" in report["source"]["source_contract_argument_summary"]["prelab_arg_names"]
    assert "--agent-parity-fixture" in report["source"]["source_status_summary"]["covered_arg_names"]
    assert "--wave1-acquisition-transcript" in report["source"]["source_contract_argument_summary"]["intentional_exclusion_arg_names"]
    assert "--wave1-acquisition-transcript" in report["source"]["source_status_summary"]["intentional_exclusion_arg_names"]
    assert report["summary"]["intentional_exclusions"] == len(report["summary"]["allowed_intentional_exclusions"])
    assert "--agent-parity-fixture" in {
        item["argument"] for item in report["arguments"] if item["status"] == "covered"
    }
    assert "--ml5-pipeline-fixture" in {
        item["argument"] for item in report["arguments"] if item["status"] == "covered"
    }
    assert "--ml5-replay-outcomes" in {
        item["argument"] for item in report["arguments"] if item["status"] == "covered"
    }
    assert "--ml6-holdout-prediction-outcomes" in {
        item["argument"] for item in report["arguments"] if item["status"] == "covered"
    }
    assert "--ml6-holdout-fixture" in {
        item["argument"] for item in report["arguments"] if item["status"] == "covered"
    }
    assert "--wave1-acquisition-transcript" in {
        item["argument"] for item in report["arguments"] if item["status"] == "intentional_exclusion"
    }


def test_build_report_flags_unexpected_missing_argument(tmp_path: Path) -> None:
    validator = tmp_path / "validate_ml_contracts.py"
    prelab = tmp_path / "ml_prelab_validation_launcher.ps1"
    validator.write_text(
        'parser.add_argument("--covered", type=Path, default=None)\n'
        'parser.add_argument("--new-contract", type=Path, default=None)\n',
        encoding="utf-8",
    )
    prelab.write_text("--covered docs/example.json\n", encoding="utf-8")

    report = coverage.build_report(report_id="test", validator_path=validator, prelab_path=prelab)

    assert report["complete"] is False
    assert report["unexpected_missing"] == ["--new-contract"]
    assert report["source"]["source_status_summary"]["complete"] is False
    assert report["source"]["source_status_summary"]["unexpected_missing_arg_names"] == ["--new-contract"]


def test_build_report_flags_missing_validator_invariant(tmp_path: Path) -> None:
    validator = tmp_path / "validate_ml_contracts.py"
    prelab = tmp_path / "ml_prelab_validation_launcher.ps1"
    validator.write_text(
        'parser.add_argument("--covered", type=Path, default=None)\n',
        encoding="utf-8",
    )
    prelab.write_text("--covered docs/example.json\n", encoding="utf-8")

    report = coverage.build_report(report_id="test", validator_path=validator, prelab_path=prelab)

    assert report["complete"] is False
    assert "operator_sequence_modes_sha256" in report["missing_validator_invariants"]
    assert "safety_assertions" in report["missing_validator_invariants"]
    assert report["source"]["source_validator_invariant_summary"]["missing_invariant_terms"] > 0
