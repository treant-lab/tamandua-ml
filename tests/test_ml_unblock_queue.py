from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_unblock_queue as queue  # noqa: E402


def dispatch_source_summary() -> dict:
    return {
        "goal_complete": False,
        "completion_state": "partial_evidence",
        "goal_snapshot_anchor_check_passed": True,
        "goal_missing_requirements": 9,
        "goal_required_evidence_total": 16,
        "goal_present_required_evidence": 7,
        "goal_usable_required_evidence": 1,
        "goal_missing_required_evidence": 9,
        "goal_unusable_present_required_evidence": 6,
        "next_unproven_requirement_id": "wave1_governed_acquisition",
        "next_unproven_requirement_phase": "01-wave1-manifest-publication",
        "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "missing_requirement_ids": ["wave1_governed_acquisition"],
        "evidence_status_summary": {"usable": 1},
        "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
    }


def test_build_report_normalizes_blockers(tmp_path: Path, monkeypatch) -> None:
    dispatch_path = tmp_path / "20260604T-ml-parallel-work-packages.json"
    dispatch = {
        "source": {
            "source_status_summary": dispatch_source_summary(),
        },
        "summary": {
            "ready_validation_only": 1,
            "blocked": 5,
        },
        "claims": [
            {
                "claim_id": "ml-ml4_live_service_benchmark",
                "package_id": "ml4_live_service_benchmark",
                "wave": 2,
                "owner_role": "ml-service",
                "parallel_group": "service",
                "claim_status": "blocked_env",
                "evidence_state": "blocked_missing_env",
                "validation_command": None,
                "execute_command": None,
                "execute_guard_env": None,
                "blockers": [
                    "dependency_not_evidence:ml1_train_candidate_and_model_card:blocked_dependency",
                    "missing_env:TAMANDUA_ML_API_KEY",
                    "missing_required_artifact:docs/benchmarks/runs/example.json",
                ],
            }
        ]
    }
    dispatch_path.write_text(json.dumps(dispatch), encoding="utf-8")
    monkeypatch.setattr(queue, "validate_contract", lambda *args: "jsonschema+built-in")

    report = queue.build_report(report_id="test", dispatch_path=dispatch_path)

    assert report["summary"]["total_items"] == 3
    assert report["summary"]["dependency"] == 1
    assert report["summary"]["artifact"] == 1
    assert report["summary"]["env"] == 1
    assert report["summary"]["readiness_blocker_links"] == 2
    assert report["summary"]["items_from_blocked_claims"] == 3
    assert report["summary"]["items_without_command_exposure"] == 3
    assert report["summary"]["items_with_resolution_command_exposure"] == 2
    assert report["summary"]["items_without_resolution_command_exposure"] == 1
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    source_summary = report["source"]["source_status_summary"]
    assert source_summary["parallel_work_packages_validated"] is True
    assert source_summary["platform_readiness_audit_validated"] is True
    assert source_summary["dispatch_claims"] == 1
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["dispatch_blockers"] == 3
    assert source_summary["queue_items"] == 3
    assert source_summary["items_from_blocked_claims"] == 3
    assert source_summary["items_without_command_exposure"] == 3
    assert source_summary["items_with_resolution_command_exposure"] == 2
    assert source_summary["items_without_resolution_command_exposure"] == 1
    assert source_summary["goal_complete"] is False
    assert source_summary["goal_snapshot_anchor_check_passed"] is True
    assert source_summary["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert source_summary["pending_items"] == 3
    assert source_summary["pending_item_ids"] == ["ml-unblock-001", "ml-unblock-002", "ml-unblock-003"]
    assert source_summary["priority_sequence_valid"] is True
    assert report["summary"]["goal_complete"] is False
    assert report["summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert [item["priority"] for item in report["items"]] == [1, 2, 3]
    assert all(item["source_claim_status"] == "blocked_env" for item in report["items"])
    assert all(item["source_evidence_state"] == "blocked_missing_env" for item in report["items"])
    assert all(item["source_validation_command_present"] is False for item in report["items"])
    assert all(item["source_execute_guard_present"] is False for item in report["items"])
    assert sum(1 for item in report["items"] if item["resolution_plan"]["command_available"] is True) == 2
    assert report["items"][0]["category"] == "dependency"
    assert report["items"][0]["readiness_blockers"] == [
        "ml4_service_benchmark:wave2_ml1_readiness_blocked"
    ]
    assert report["items"][2]["readiness_blockers"] == [
        "ml4_service_benchmark:missing_env:TAMANDUA_ML_API_KEY"
    ]
    assert report["items"][2]["resolution_plan"]["validation_command"]
    assert "value redacted" in report["items"][2]["resolution_plan"]["validation_command"]


def test_build_report_exposes_ready_dependency_resolution_command_for_canonical_queue() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = queue.build_report(
        report_id="test",
        dispatch_path=runs / "20260604T-ml-parallel-work-packages.json",
        platform_audit_path=runs / "20260604T-ml-platform-readiness-audit.json",
    )

    assert report["summary"]["total_items"] == 13
    assert report["summary"]["items_without_command_exposure"] == 13
    assert report["summary"]["items_with_resolution_command_exposure"] == 13
    assert report["summary"]["items_without_resolution_command_exposure"] == 0
    first = report["items"][0]
    assert first["target"] == "ml_data_governed_acquisition"
    assert first["resolution_plan"]["command_available"] is True
    assert first["resolution_plan"]["validation_command"].endswith("wave_1_real_acquisition_launcher.ps1")
    assert first["resolution_plan"]["execute_command"].endswith("wave_1_real_acquisition_launcher.ps1 -Execute")
    assert first["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset" in first["resolution_plan"]["operator_note"]
    assert "metadata-only holdout_candidate" in first["resolution_plan"]["operator_note"]
    api_key = next(item for item in report["items"] if item["target"] == "TAMANDUA_ML_API_KEY")
    assert api_key["resolution_plan"]["command_available"] is True
    assert api_key["resolution_plan"]["execute_command"] is None
    assert "value redacted" in api_key["resolution_plan"]["validation_command"]
    ml5_outcomes = next(
        item for item in report["items"] if item["target"] == "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.json"
    )
    assert ml5_outcomes["resolution_plan"]["command_available"] is True
    assert "build_ml_replay_holdout_outcomes.py" in ml5_outcomes["resolution_plan"]["validation_command"]
    model_contract = next(
        item for item in report["items"] if item["target"] == "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"
    )
    assert model_contract["resolution_plan"]["command_available"] is True
    assert model_contract["resolution_plan"]["validation_command"].endswith("wave_2_ml1_candidate_launcher.ps1")
    assert model_contract["resolution_plan"]["execute_guard_env"] == "TAMANDUA_ALLOW_ML_TRAINING"
    onnx_metadata = next(
        item for item in report["items"] if item["target"] == "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json"
    )
    assert onnx_metadata["resolution_plan"]["command_available"] is True
    assert onnx_metadata["resolution_plan"]["validation_command"].endswith("wave_2_ml1_candidate_launcher.ps1")
