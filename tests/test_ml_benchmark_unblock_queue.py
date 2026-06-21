from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
if not SCRIPTS.exists():
    SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_unblock_queue as queue  # noqa: E402

ROOT = queue.ROOT


GOAL_SNAPSHOT = {
    "goal_complete": False,
    "completion_state": "partial_evidence",
    "goal_snapshot_anchor_check_passed": True,
    "goal_missing_requirements": 9,
    "goal_required_evidence_total": 16,
    "goal_present_required_evidence": 4,
    "goal_usable_required_evidence": 1,
    "goal_missing_required_evidence": 12,
    "goal_unusable_present_required_evidence": 3,
    "next_unproven_requirement_id": "wave1_governed_acquisition",
    "next_unproven_requirement_phase": "01-wave1-manifest-publication",
    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "missing_requirement_ids": ["wave1_governed_acquisition"],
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
        "pending_targets": ["manifest_publish_receipt_incomplete"],
        "required_evidence": ["wave1-transcript.json"],
        "missing_or_unusable_evidence": ["wave1-transcript.json"],
    },
}


def test_build_report_normalizes_lane_blockers(tmp_path: Path, monkeypatch) -> None:
    matrix_path = tmp_path / "matrix.json"
    bundle_path = tmp_path / "bundle.json"
    consistency_path = tmp_path / "consistency.json"
    platform_path = tmp_path / "platform.json"
    matrix_path.write_text("{}", encoding="utf-8")
    bundle_path.write_text("{}", encoding="utf-8")
    consistency_path.write_text("{}", encoding="utf-8")
    platform_path.write_text("{}", encoding="utf-8")
    matrix = {
        "source": {
            "source_status_summary": {
                **GOAL_SNAPSHOT,
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
            }
        },
        "lanes": [
            {"lane_id": "ML-0", "blockers": []},
            {
                "lane_id": "ML-1",
                "scope": "isolated_model",
                "parallel_group": "model-quality",
                "blockers": [
                    "manifest_publish_receipt_incomplete",
                    "missing_canonical_dataset_manifest",
                    "ml_execution_master_handoff_not_ready",
                    "ml_execution_master_handoff_valid",
                    "ml_execution_master_handoff_lab_execution_guards_set",
                    "wave2_ml1_lab_execution_guards_set",
                ],
                "promotion_gate": "Quality gate pass.",
            },
            {
                "lane_id": "ML-4",
                "scope": "service_api",
                "parallel_group": "service",
                "blockers": [
                    "missing_env:TAMANDUA_ML_API_KEY",
                    "wave2_ml2_ml3_lab_execution_guards_set",
                    "wave2_ml4_lab_execution_guards_set",
                ],
                "promotion_gate": "Service pass.",
            },
        ]
    }
    bundle = {
        "lane_files": [
            {"lane_id": "ML-1", "path": "ml-1.md"},
            {"lane_id": "ML-4", "path": "ml-4.md"},
        ]
    }
    monkeypatch.setattr(queue, "validate_contract", lambda *args: "jsonschema+built-in")
    consistency = {
        "consistent": True,
        "summary": {
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
        },
    }
    platform = {"completion_requirements": [], "required_artifacts": {}}
    monkeypatch.setattr(
        queue,
        "load_json",
        lambda path: (
            consistency
            if path == consistency_path
            else platform
            if path == platform_path
            else bundle
            if path == bundle_path
            else matrix
        ),
    )

    report = queue.build_report(
        report_id="test",
        matrix_path=matrix_path,
        bundle_path=bundle_path,
        consistency_path=consistency_path,
        platform_readiness_path=platform_path,
    )

    assert report["summary"]["total_items"] == 3
    assert report["summary"]["dependency"] == 1
    assert report["summary"]["artifact"] == 1
    assert report["summary"]["env"] == 1
    assert report["summary"]["items_with_resolution_command_exposure"] == 3
    assert report["summary"]["items_without_resolution_command_exposure"] == 0
    assert report["items"][0]["category"] == "dependency"
    assert report["items"][0]["resolution_plan"]["command_available"] is True
    assert report["items"][0]["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["source"]["source_status_summary"]["pending_items"] == 3
    assert report["source"]["source_status_summary"]["blocked_lane_count"] == 2
    assert report["source"]["source_status_summary"]["blocked_lane_ids"] == ["ML-1", "ML-4"]
    assert report["source"]["source_status_summary"]["priority_sequence_valid"] is True
    assert report["source"]["source_status_summary"]["upstream_ready_validation_only"] == 1
    assert report["source"]["source_status_summary"]["upstream_blocked"] == 5
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert {item["blocker"] for item in report["items"]} == {
        "manifest_publish_receipt_incomplete",
        "missing_canonical_dataset_manifest",
        "missing_env:TAMANDUA_ML_API_KEY",
    }
    assert not any(
        item["blocker"] in queue.SKIPPED_BENCHMARK_LANE_BLOCKERS
        for item in report["items"]
    )


def test_build_report_exposes_wave1_resolution_commands_for_canonical_benchmark_queue() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    matrix_path = runs / "20260604T-ml-benchmark-execution-matrix.json"
    if not matrix_path.exists():
        pytest.skip("canonical benchmark run artifacts are not included in this mirror layout")

    report = queue.build_report(
        report_id="test",
        matrix_path=matrix_path,
        bundle_path=runs / "20260604T-ml-benchmark-handoff-bundle.json",
        consistency_path=runs / "20260604T-ml-benchmark-handoff-consistency.json",
        platform_readiness_path=runs / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json",
    )

    assert report["summary"]["total_items"] == 40
    assert report["summary"]["other"] == 9
    assert report["summary"]["items_with_resolution_command_exposure"] == 40
    assert report["summary"]["items_without_resolution_command_exposure"] == 0
    exposed = [item for item in report["items"] if item["resolution_plan"]["command_available"] is True]
    assert {item["target"] for item in exposed} == {
        "manifest_publish_receipt_incomplete",
        "missing_canonical_dataset_manifest",
        "wave2_ml1_readiness_blocked",
        "missing_candidate_onnx_model",
        "missing_candidate_onnx_metadata",
        "missing_ml1_benchmark_report",
        "missing_ml1_model_contract",
        "missing_ml1_model_card",
        "wave2_ml2_ml3_readiness_blocked",
        "missing_ml3_agent_parity_report",
        "wave2_ml4_readiness_blocked",
        "missing_ml4_service_report",
        "missing_ml5_replay_outcomes",
        "missing_ml6_holdout_prediction_outcomes",
        "TAMANDUA_ML_API_KEY",
        "TAMANDUA_ML_TRAINING_CUTOFF",
        "wave1_governed_acquisition",
        "wave1_sanitized_manifest",
        "ml1_model_contract_and_card",
        "ml2_pytorch_onnx_parity",
        "ml3_agent_onnx_parity",
        "ml4_service_benchmark",
        "ml5_tamandua_replay",
        "ml5_pipeline_report",
        "ml6_cross_time_holdout",
    }
    by_target = {item["target"]: item for item in report["items"]}
    assert by_target["manifest_publish_receipt_incomplete"]["resolution_plan"]["execute_guard_env"] == (
        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    )
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset" in (
        by_target["manifest_publish_receipt_incomplete"]["resolution_plan"]["operator_note"]
    )
    assert "metadata-only holdout_candidate" in (
        by_target["manifest_publish_receipt_incomplete"]["resolution_plan"]["operator_note"]
    )
    assert by_target["missing_ml1_benchmark_report"]["resolution_plan"]["validation_command"].endswith(
        "wave_2_ml1_candidate_launcher.ps1"
    )
    assert by_target["missing_ml1_benchmark_report"]["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_TRAINING"
    assert by_target["missing_ml1_model_contract"]["resolution_plan"]["validation_command"].startswith(
        "python apps\\tamandua_ml\\scripts\\generate_model_contract.py"
    )
    assert by_target["missing_ml1_model_contract"]["resolution_plan"]["execute_guard_env"] is None
    assert by_target["missing_ml1_model_card"]["resolution_plan"]["validation_command"].startswith(
        "python apps\\tamandua_ml\\scripts\\generate_model_card.py"
    )
    assert by_target["missing_ml1_model_card"]["resolution_plan"]["execute_guard_env"] is None
    assert by_target["missing_ml3_agent_parity_report"]["resolution_plan"]["validation_command"].endswith(
        "wave_2_ml2_ml3_parity_launcher.ps1"
    )
    assert by_target["missing_ml3_agent_parity_report"]["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_PARITY"
    assert by_target["missing_ml4_service_report"]["resolution_plan"]["validation_command"].endswith(
        "wave_2_ml4_service_launcher.ps1"
    )
    assert by_target["missing_ml4_service_report"]["resolution_plan"]["execute_guard_env"] == (
        "TAMANDUA_ALLOW_ML_SERVICE_BENCH"
    )

    assert "lowercase SHA-256" in by_target["missing_candidate_onnx_model"]["resolution_plan"]["operator_note"]
    assert "deterministic_detected/ml_detected" in by_target["missing_ml5_replay_outcomes"]["resolution_plan"]["operator_note"]
    assert by_target["missing_ml5_replay_outcomes"]["resolution_plan"]["validation_command"].startswith(
        "python apps\\tamandua_ml\\scripts\\build_ml_replay_holdout_outcomes.py --kind ml5"
    )
    assert by_target["missing_ml5_replay_outcomes"]["resolution_plan"]["execute_guard_env"] is None
    assert "VX/InTheWild remains metadata-only holdout_candidate" in by_target["missing_ml6_holdout_prediction_outcomes"]["resolution_plan"]["operator_note"]
    assert by_target["ml5_pipeline_report"]["resolution_plan"]["validation_command"].endswith(
        "wave_3_ml5_pipeline_launcher.ps1"
    )
    assert by_target["ml5_pipeline_report"]["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY"
    assert by_target["ml6_cross_time_holdout"]["resolution_plan"]["validation_command"].endswith(
        "wave_3_ml6_holdout_launcher.ps1"
    )
    assert by_target["ml6_cross_time_holdout"]["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_HOLDOUT"
    assert by_target["missing_ml6_holdout_prediction_outcomes"]["resolution_plan"]["validation_command"].startswith(
        "python apps\\tamandua_ml\\scripts\\build_ml_replay_holdout_outcomes.py --kind ml6"
    )
    assert by_target["missing_ml6_holdout_prediction_outcomes"]["resolution_plan"]["execute_guard_env"] is None
    assert "do not inline the API key" in by_target["TAMANDUA_ML_API_KEY"]["resolution_plan"]["operator_note"]
    assert by_target["TAMANDUA_ML_API_KEY"]["resolution_plan"]["kind"] == "ml4_api_key_env_validation"
    assert by_target["TAMANDUA_ML_API_KEY"]["resolution_plan"]["execute_guard_env"] is None
    assert "value redacted" in by_target["TAMANDUA_ML_API_KEY"]["resolution_plan"]["validation_command"]
    assert "ISO-8601 timestamp" in by_target["TAMANDUA_ML_TRAINING_CUTOFF"]["resolution_plan"]["operator_note"]
    assert by_target["TAMANDUA_ML_TRAINING_CUTOFF"]["resolution_plan"]["kind"] == "ml6_training_cutoff_env_validation"
    assert by_target["TAMANDUA_ML_TRAINING_CUTOFF"]["resolution_plan"]["execute_guard_env"] is None
    assert "DateTimeOffset" in by_target["TAMANDUA_ML_TRAINING_CUTOFF"]["resolution_plan"]["validation_command"]
