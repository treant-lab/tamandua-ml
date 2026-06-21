from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

MONOREPO_ROOT = Path(__file__).resolve().parents[3]
IS_STANDALONE = not (MONOREPO_ROOT / "apps" / "tamandua_ml").exists()
ROOT = MONOREPO_ROOT if not IS_STANDALONE else Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts" if not IS_STANDALONE else ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_execution_master_handoff as master_handoff  # noqa: E402


def platform_fixture_for_ml1_report(report_ref: str) -> dict:
    ids = [
        ("wave1_governed_acquisition", "Wave 1", ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"]),
        ("wave1_sanitized_manifest", "Wave 1", ["docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"]),
        ("ml1_model_quality", "ML-1", [report_ref]),
        ("ml1_model_contract_and_card", "ML-1", ["docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md"]),
        ("ml2_pytorch_onnx_parity", "ML-2", ["docs/benchmarks/runs/ml-prod-candidate-v1-ml2-parity.json"]),
        ("ml3_agent_onnx_parity", "ML-3", ["docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json"]),
        ("ml4_service_benchmark", "ML-4", ["docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json"]),
        ("ml5_tamandua_replay", "ML-5", ["docs/benchmarks/runs/ml-prod-candidate-v1-ml5-pipeline.json"]),
        ("ml6_cross_time_holdout", "ML-6", ["docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout.json"]),
        ("public_claim_evidence_boundary", "ML-0", ["tools/detection_validation/ml_public_claims_guard.py"]),
    ]
    return {
        "production_candidate_ready": False,
        "blockers": [],
        "completion_summary": {
            "total_requirements": 10,
            "proven": 0,
            "incomplete": 0,
            "missing": 10,
            "goal_ready": False,
        },
        "completion_requirements": [
            {
                "requirement_id": requirement_id,
                "lane": lane,
                "status": "missing",
                "evidence_refs": [{"path": ref, "exists": False} for ref in refs],
                "blockers": ["missing_evidence"],
            }
            for requirement_id, lane, refs in ids
        ],
    }


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_summarizes_next_gate_and_parallel_batches() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert report["blockers"] == ["wave1_lab_operator_not_ready"]
    assert report["next_gate"]["package_id"] == "ml_data_governed_acquisition"
    assert report["next_gate"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert "-Execute" not in report["next_gate"]["validation_command"]
    assert "-Execute" in report["next_gate"]["execute_command"]
    assert report["summary"]["next_gate_package_id"] == report["next_gate"]["package_id"]
    assert report["summary"]["next_gate_action_type"] == report["next_gate"]["action_type"]
    assert report["summary"]["next_gate_validation_command"] == report["next_gate"]["validation_command"]
    assert report["summary"]["next_gate_execute_command"] == report["next_gate"]["execute_command"]
    assert report["summary"]["next_gate_execute_guard_env"] == report["next_gate"]["execute_guard_env"]
    assert report["next_gate"]["validation_run_evidence"]["ready_validation_only_evidence"] is True
    assert report["next_gate"]["validation_run_evidence"]["execute_guard_absent"] is True
    assert report["summary"]["next_gate_validation_run_ready"] is True
    assert report["summary"]["next_gate_validation_run_returncode"] == 0
    assert report["summary"]["next_gate_validation_run_guard_absent"] is True
    assert report["summary"]["next_gate_validation_run_matches_next_gate"] is True
    assert report["summary"]["next_gate_validation_run_no_real_operation_evidence"] is True
    assert report["source"]["source_status_summary"]["critical_path_first_phase"] == "01-wave1-manifest-publication"
    assert report["source"]["source_status_summary"]["critical_path_evidence_item_count"] == 59
    assert report["source"]["source_status_summary"]["critical_path_evidence_usable_for_goal"] == 0
    assert report["source"]["unblock_validation_status"].endswith("20260604T-ml-unblock-validation-status.json")
    assert report["source"]["source_status_summary"]["unblock_actionability_ready"] is True
    assert report["source"]["source_status_summary"]["unblock_total_items"] == 13
    assert report["source"]["source_status_summary"]["unblock_items_with_resolution_command_exposure"] == 13
    assert report["source"]["source_status_summary"]["unblock_items_without_resolution_command_exposure"] == 0
    assert report["source"]["source_status_summary"]["unblock_handoff_items_with_resolution_command_exposure"] == 13
    assert report["source"]["source_status_summary"]["unblock_handoff_items_without_resolution_command_exposure"] == 0
    assert report["source"]["source_status_summary"]["ready_validation_only_claim_ids"] == ["ml-ml_data_governed_acquisition"]
    assert report["source"]["source_status_summary"]["wave1_lab_standby_readiness_validated"] is True
    assert report["source"]["source_status_summary"]["wave1_local_training_readiness_validated"] is True
    assert report["source"]["source_status_summary"]["wave1_goal_snapshot_anchor_check_passed"] is True
    assert report["source"]["source_status_summary"]["wave1_lab_standby_readiness_ready"] is True
    assert report["source"]["source_status_summary"]["wave1_local_training_readiness_ready"] is True
    assert report["source"]["source_status_summary"]["wave1_packet_consistency_lab_standby_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["wave1_packet_consistency_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert (
        report["source"]["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"]
        == "jsonschema+built-in"
    )
    assert report["source"]["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is True
    assert report["source"]["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is True
    assert report["source"]["source_status_summary"]["wave1_operator_path_steps"] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "transcript",
        "post_acquisition_refresh",
        "post_acquisition_publish",
        "post_manifest_refresh",
    ]
    assert report["source"]["source_status_summary"]["wave1_operator_path_step_count"] == 7
    assert report["source"]["source_status_summary"]["wave1_operator_publish_guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
    assert report["source"]["wave1_guarded_run_command_packet"].endswith(
        "20260604T-ml-wave1-guarded-run-command-packet.json"
    )
    assert report["source"]["wave1_guarded_run_command_packet_validation"] == "jsonschema"
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_present"] is False
    assert report["vx_policy"]["vx_download_authorized_by_this_packet"] is False
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_allowed_in_training_splits"] is False
    assert report["source"]["source_status_summary"]["wave1_guarded_run_command_packet_schema_validated"] is True
    assert (
        report["source"]["source_status_summary"]["wave1_guarded_packet_vx_archive_download_guard_env"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    )
    assert report["source"]["source_status_summary"]["wave1_guarded_packet_vx_download_authorized"] is False
    assert report["source"]["source_status_summary"]["wave1_guarded_packet_vx_inventory_metadata_only"] is True
    assert report["source"]["source_status_summary"]["wave1_guarded_packet_vx_samples_allowed_in_training_splits"] is False
    assert report["summary"]["wave1_lab_standby_readiness_ready"] is True
    assert report["summary"]["wave1_local_training_readiness_ready"] is True
    assert report["summary"]["wave1_packet_consistency_lab_standby_guard_proof_mismatch_count"] == 0
    assert report["summary"]["wave1_packet_consistency_ml_lab_standby_guards_unset"] is True
    assert report["summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "jsonschema+built-in"
    assert report["summary"]["wave1_acceptance_intake_transcript_contract_valid"] is True
    assert report["summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is True
    assert report["summary"]["wave1_operator_path_steps"] == 7
    assert report["summary"]["wave1_operator_publish_guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
    assert report["summary"]["wave1_guarded_run_command_packet_schema_validated"] is True
    assert report["summary"]["wave1_guarded_packet_vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["summary"]["wave1_guarded_packet_vx_download_authorized"] is False
    assert report["summary"]["wave1_guarded_packet_vx_inventory_metadata_only"] is True
    assert report["summary"]["wave1_guarded_packet_vx_samples_allowed_in_training_splits"] is False
    assert report["summary"]["critical_path_steps"] == 23
    assert report["summary"]["critical_path_evidence_item_count"] == 59
    assert report["summary"]["critical_path_evidence_usable_for_goal"] == 0
    assert report["summary"]["unblock_actionability_ready"] is True
    assert report["summary"]["unblock_total_items"] == 13
    assert report["summary"]["unblock_pending_items"] == 13
    assert report["summary"]["unblock_items_with_resolution_command_exposure"] == 13
    assert report["summary"]["unblock_items_without_resolution_command_exposure"] == 0
    assert report["summary"]["unblock_handoff_items_with_resolution_command_exposure"] == 13
    assert report["summary"]["unblock_handoff_items_without_resolution_command_exposure"] == 0
    assert report["summary"]["execution_sequence_phases"] == 6
    assert report["summary"]["goal_complete"] is False
    assert report["summary"]["completion_state"] == "partial_evidence"
    assert report["summary"]["goal_missing_requirements"] == 9
    assert report["summary"]["goal_required_evidence_total"] == 16
    assert report["summary"]["goal_present_required_evidence"] == 5
    assert report["summary"]["goal_usable_required_evidence"] == 1
    assert report["summary"]["goal_missing_required_evidence"] == 11
    assert report["summary"]["goal_unusable_present_required_evidence"] == 4
    assert report["summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["summary"]["next_unproven_requirement_phase"] == "01-wave1-manifest-publication"
    assert report["summary"]["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["summary"]["wave1_goal_snapshot_anchor_check_passed"] is True
    assert report["summary"]["missing_requirement_ids"] == report["goal_completion_audit"]["missing_requirement_ids"]
    assert report["summary"]["missing_required_evidence_refs"] == [
        ref
        for requirement in report["goal_completion_audit"]["requirements"]
        if requirement["status"] != "proven"
        for ref in requirement["required_evidence"]
    ]
    assert report["summary"]["missing_required_evidence_by_requirement"] == {
        requirement["id"]: requirement["required_evidence"]
        for requirement in report["goal_completion_audit"]["requirements"]
        if requirement["status"] != "proven"
    }
    assert len(report["critical_path"]) == 23
    assert len(report["execution_sequence"]) == 6
    assert report["goal_completion_audit"]["complete"] is False
    assert report["goal_completion_audit"]["completion_state"] == "partial_evidence"
    assert report["goal_completion_audit"]["evidence_status_summary"] == {
        "total_required_evidence": 16,
        "present_required_evidence": 5,
        "usable_required_evidence": 1,
        "missing_required_evidence": 11,
        "unusable_present_required_evidence": 4,
        "by_status": {
            "blocked_artifact": 4,
            "missing": 11,
            "usable": 1,
        },
    }
    assert report["goal_completion_audit"]["next_unproven_requirement"] == {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": [
            "manifest_publish_receipt_incomplete",
            "missing_canonical_dataset_manifest",
        ],
        "required_evidence": [
            "D:\\treant\\tamandua\\docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.json",
            "D:\\treant\\tamandua\\docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json",
        ],
        "missing_or_unusable_evidence": [
            "D:\\treant\\tamandua\\docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.json",
            "D:\\treant\\tamandua\\docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json",
        ],
    }
    assert report["goal_completion_audit"]["missing_requirement_ids"] == [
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
    assert report["goal_completion_audit"]["requirements"][0]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["goal_completion_audit"]["requirements"][-2]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_HOLDOUT"
    assert report["goal_completion_audit"]["requirements"][-1]["id"] == "public_claim_evidence_boundary"
    assert report["goal_completion_audit"]["requirements"][-1]["execute_guard_env"] == ""
    assert report["goal_completion_audit"]["requirements"][-1]["status"] == "proven"
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][0]["ref"].endswith(
        "docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.json"
    ) or report["goal_completion_audit"]["requirements"][0]["evidence"][0]["ref"].endswith(
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"
    )
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][0]["present"] is True
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][0]["usable"] is False
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][0]["status"] == "blocked_artifact"
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][1]["present"] is True
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][1]["usable"] is False
    assert report["goal_completion_audit"]["requirements"][0]["evidence"][1]["status"] == "blocked_artifact"
    assert report["goal_completion_audit"]["requirements"][1]["evidence"][0]["status"] == "blocked_artifact"
    assert report["goal_completion_audit"]["requirements"][1]["evidence"][1]["present"] is True
    assert report["goal_completion_audit"]["requirements"][1]["evidence"][1]["usable"] is False
    assert report["goal_completion_audit"]["requirements"][1]["evidence"][1]["status"] == "blocked_artifact"
    assert report["goal_completion_audit"]["requirements"][1]["evidence"][2]["present"] is False
    assert report["goal_completion_audit"]["requirements"][1]["evidence"][2]["status"] == "missing"
    assert report["goal_completion_audit"]["requirements"][6]["required_evidence"][-1].endswith(
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json"
    ) or report["goal_completion_audit"]["requirements"][6]["required_evidence"][-1].endswith(
        "docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml4-api.json"
    )
    assert report["execution_sequence"][0]["phase"] == "01-wave1-manifest-publication"
    assert report["execution_sequence"][0]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert [item["step"] for item in report["execution_sequence"][0]["operator_subsequence"]] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "transcript",
        "post_acquisition_refresh",
        "post_acquisition_publish",
        "post_manifest_refresh",
    ]
    assert report["execution_sequence"][0]["operator_subsequence"][2]["guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["execution_sequence"][0]["operator_subsequence"][-2]["guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
    assert report["execution_sequence"][0]["operator_subsequence"][-1]["guard_env"] == ""
    assert report["execution_sequence"][1]["operator_subsequence"] == []
    assert report["execution_sequence"][1]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_TRAINING"
    assert report["execution_sequence"][4]["phase"] == "05-platform-replay"
    assert len(report["parallel_batches"]) == 2


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_blocks_if_wave1_handoff_is_not_safe(monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    original_load_json = master_handoff.load_json

    def fake_load_json(path: Path) -> dict:
        value = copy.deepcopy(original_load_json(path))
        if path.name == "20260604T-ml-wave1-operator-handoff-index.json":
            value["safe_for_operator"] = False
            value["blockers"] = ["operator_path_steps_mismatch"]
        return value

    monkeypatch.setattr(master_handoff, "load_json", fake_load_json)

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert "wave1_lab_operator_not_ready" in report["blockers"]


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_blocks_if_wave1_lab_readiness_is_not_green(monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    original_load_json = master_handoff.load_json

    def fake_load_json(path: Path) -> dict:
        value = copy.deepcopy(original_load_json(path))
        if path.name == "20260604T-ml-wave1-operator-handoff-index.json":
            value["source_status_summary"]["ml_lab_standby_readiness_ready"] = False
        return value

    monkeypatch.setattr(master_handoff, "load_json", fake_load_json)

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert "wave1_lab_standby_readiness_not_ready" in report["blockers"]


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_blocks_if_wave1_goal_snapshot_anchor_fails(monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    original_load_json = master_handoff.load_json

    def fake_load_json(path: Path) -> dict:
        value = copy.deepcopy(original_load_json(path))
        if path.name == "20260604T-ml-wave1-operator-handoff-index.json":
            value["source_status_summary"]["goal_snapshot_anchor_check_passed"] = False
        return value

    monkeypatch.setattr(master_handoff, "load_json", fake_load_json)

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert "wave1_goal_snapshot_anchor_check_failed" in report["blockers"]


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_blocks_if_wave1_local_training_readiness_is_not_green(monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    original_load_json = master_handoff.load_json

    def fake_load_json(path: Path) -> dict:
        value = copy.deepcopy(original_load_json(path))
        if path.name == "20260604T-ml-wave1-operator-handoff-index.json":
            value["source_status_summary"]["ml_local_training_readiness_ready"] = False
        return value

    monkeypatch.setattr(master_handoff, "load_json", fake_load_json)

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert "wave1_local_training_readiness_not_ready" in report["blockers"]


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_blocks_if_wave1_lab_guard_proof_mismatches(monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    original_load_json = master_handoff.load_json

    def fake_load_json(path: Path) -> dict:
        value = copy.deepcopy(original_load_json(path))
        if path.name == "20260604T-ml-wave1-operator-handoff-index.json":
            value["source_status_summary"]["packet_consistency_lab_standby_guard_proof_mismatch_count"] = 1
        return value

    monkeypatch.setattr(master_handoff, "load_json", fake_load_json)

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert "wave1_lab_standby_guard_proof_mismatch" in report["blockers"]


@pytest.mark.skipif(IS_STANDALONE, reason="standalone ML mirror omits full lab coordination evidence")
def test_build_report_blocks_if_wave1_lab_guards_are_set(monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    original_load_json = master_handoff.load_json

    def fake_load_json(path: Path) -> dict:
        value = copy.deepcopy(original_load_json(path))
        if path.name == "20260604T-ml-wave1-operator-handoff-index.json":
            value["source_status_summary"]["packet_consistency_ml_lab_standby_guards_unset"] = False
        return value

    monkeypatch.setattr(master_handoff, "load_json", fake_load_json)

    report = master_handoff.build_report(
        report_id="test",
        execution_status_path=runs / "20260604T-ml-execution-status.json",
        parallel_work_packages_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
        wave1_operator_handoff_path=runs / "20260604T-ml-wave1-operator-handoff-index.json",
        benchmark_critical_path_path=runs / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
        benchmark_actionability_audit_path=runs / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json",
        unblock_validation_status_path=runs / "20260604T-ml-unblock-validation-status.json",
        prelab_contract_coverage_path=runs / "20260604T-ml-prelab-contract-coverage.json",
        next_action_validation_run_path=runs / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json",
    )

    assert report["ready_for_lab_operator"] is False
    assert "wave1_lab_standby_execution_guards_set" in report["blockers"]


def test_goal_completion_audit_rejects_smoke_ml1_report(tmp_path: Path) -> None:
    smoke_report = {
        "kind": "MLBenchmarkReport",
        "lane": "ML-1",
        "dataset": {"dataset_id": "tamandua_ml_smoke_contract"},
        "quality_gate": {"status": "pass"},
        "claim_boundary": "Smoke fixture only; not production evidence.",
    }
    canonical = tmp_path / "docs" / "benchmarks" / "runs" / "ml-prod-candidate-v1-ml1.json"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(json.dumps(smoke_report), encoding="utf-8")
    original_root = master_handoff.ROOT
    master_handoff.ROOT = tmp_path
    try:
        audit = master_handoff.build_goal_completion_audit(
            source_summary={"platform_production_candidate_ready": False, "platform_blocker_count": 0},
            execution_sequence=[
                {
                    "phase": "02-ml1-candidate-quality",
                    "title": "ML-1",
                    "current_state": "blocked_upstream_evidence",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
                    "required_evidence_paths": [],
                    "pending_targets": [],
                }
            ],
            platform=platform_fixture_for_ml1_report("docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json"),
        )
    finally:
        master_handoff.ROOT = original_root

    target = next(item for item in audit["requirements"] if item["id"] == "ml1_model_quality")
    assert target["evidence"][0]["present"] is True
    assert target["evidence"][0]["usable"] is False
    assert target["evidence"][0]["status"] == "smoke_artifact"


def test_goal_completion_audit_marks_wrong_lane_benchmark_not_usable(tmp_path: Path, monkeypatch) -> None:
    wrong_lane = {
        "kind": "MLBenchmarkReport",
        "lane": "ML-0",
        "dataset": {"dataset_id": "ml-prod-candidate-v1"},
        "quality_gate": {"status": "pass"},
        "claim_boundary": "Production candidate benchmark.",
    }
    canonical = tmp_path / "docs" / "benchmarks" / "runs" / "ml-prod-candidate-v1-ml1.json"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(json.dumps(wrong_lane), encoding="utf-8")
    monkeypatch.setattr(master_handoff, "ROOT", tmp_path)

    audit = master_handoff.build_goal_completion_audit(
        source_summary={"platform_production_candidate_ready": False, "platform_blocker_count": 0},
        execution_sequence=[
            {
                "phase": "02-ml1-candidate-quality",
                "title": "ML-1",
                "current_state": "blocked_upstream_evidence",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
                "required_evidence_paths": [],
                "pending_targets": [],
            }
        ],
        platform=platform_fixture_for_ml1_report("docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json"),
    )

    target = next(item for item in audit["requirements"] if item["id"] == "ml1_model_quality")
    assert target["evidence"][0]["present"] is True
    assert target["evidence"][0]["usable"] is False
    assert target["evidence"][0]["status"] == "wrong_lane"
