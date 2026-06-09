import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_unblock_validation_status as status  # noqa: E402


def test_evaluate_dependency_resolves_only_when_evidence_exists() -> None:
    item = {
        "unblock_id": "ml-unblock-001",
        "claim_id": "ml-ml1_train_candidate_and_model_card",
        "package_id": "ml1_train_candidate_and_model_card",
        "wave": 2,
        "owner_role": "ml-training",
        "parallel_group": "model-quality",
        "category": "dependency",
        "target": "ml_data_governed_acquisition",
        "priority": 1,
        "readiness_blockers": [],
    }

    resolved = status.evaluate_item(item, {"ml_data_governed_acquisition": {"claim_status": "evidence_exists"}}, {})
    pending = status.evaluate_item(item, {"ml_data_governed_acquisition": {"claim_status": "ready"}}, {})

    assert resolved["resolved"] is True
    assert pending["resolution_state"] == "pending"


def test_evaluate_dependency_stays_pending_when_readiness_blocker_is_active() -> None:
    item = {
        "unblock_id": "ml-unblock-002",
        "claim_id": "ml-ml2_ml3_onnx_agent_parity",
        "package_id": "ml2_ml3_onnx_agent_parity",
        "wave": 2,
        "owner_role": "ml-agent",
        "parallel_group": "agent-parity",
        "category": "dependency",
        "target": "ml1_train_candidate_and_model_card",
        "priority": 2,
        "readiness_blockers": ["ml2_ml3_parity:wave2_ml1_readiness_blocked"],
    }

    result = status.evaluate_item(
        item,
        {"ml1_train_candidate_and_model_card": {"claim_status": "evidence_exists"}},
        {},
        {"ml2_ml3_parity:wave2_ml1_readiness_blocked"},
    )

    assert result["primary_resolved"] is True
    assert result["resolved"] is False
    assert result["readiness_blockers_active"] == ["ml2_ml3_parity:wave2_ml1_readiness_blocked"]
    assert result["readiness_evidence_paths"] == []


def test_evaluate_ml1_wave1_readiness_blockers_include_evidence_paths() -> None:
    item = {
        "unblock_id": "ml-unblock-001",
        "claim_id": "ml-ml1_train_candidate_and_model_card",
        "package_id": "ml1_train_candidate_and_model_card",
        "wave": 2,
        "owner_role": "ml-training",
        "parallel_group": "model-quality",
        "category": "dependency",
        "target": "ml_data_governed_acquisition",
        "priority": 1,
        "readiness_blockers": [
            "ml1_candidate:manifest_publish_receipt_incomplete",
            "ml1_candidate:missing_canonical_dataset_manifest",
        ],
    }

    result = status.evaluate_item(item, {"ml_data_governed_acquisition": {"claim_status": "ready_validation_only"}}, {})

    assert "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json" in result["readiness_evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json" in result["readiness_evidence_paths"]
    assert "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json" in result["readiness_evidence_paths"]


def test_evaluate_env_rejects_placeholder() -> None:
    item = {
        "unblock_id": "ml-unblock-010",
        "claim_id": "ml-ml4_live_service_benchmark",
        "package_id": "ml4_live_service_benchmark",
        "wave": 2,
        "owner_role": "ml-service",
        "parallel_group": "service",
        "category": "env",
        "target": "TAMANDUA_ML_API_KEY",
        "priority": 10,
        "readiness_blockers": [],
    }

    result = status.evaluate_item(item, {}, {"TAMANDUA_ML_API_KEY": "<ml-service-api-key>"})

    assert result["resolved"] is False
    assert result["resolution_state"] == "pending"


def test_build_report_includes_category_status_rollups() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = status.build_report(
        report_id="test",
        dispatch_path=runs / "20260604T-ml-parallel-work-packages.json",
        queue_path=runs / "20260604T-ml-unblock-queue.json",
        bundle_path=runs / "20260604T-ml-unblock-handoff-bundle.json",
        platform_audit_path=runs / "20260604T-ml-platform-readiness-audit.json",
        environ={},
    )

    pending_by_category = report["source"]["source_status_summary"]["pending_by_category"]
    resolved_by_category = report["source"]["source_status_summary"]["resolved_by_category"]

    assert set(pending_by_category) == {"dependency", "artifact", "env", "other"}
    assert set(resolved_by_category) == {"dependency", "artifact", "env", "other"}
    assert pending_by_category == report["summary"]["pending_by_category"]
    assert resolved_by_category == report["summary"]["resolved_by_category"]
    assert report["source"]["source_status_summary"]["upstream_ready_validation_only"] == 1
    assert report["source"]["source_status_summary"]["upstream_blocked"] == 5
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert report["source"]["source_status_summary"]["items_from_blocked_claims"] == report["summary"]["total_items"]
    assert report["source"]["source_status_summary"]["items_without_command_exposure"] == report["summary"]["total_items"]
    assert report["source"]["source_status_summary"]["handoff_items_from_blocked_claims"] == report["summary"]["total_items"]
    assert report["source"]["source_status_summary"]["handoff_items_without_command_exposure"] == report["summary"]["total_items"]
    assert report["source"]["source_status_summary"]["items_with_resolution_command_exposure"] == 13
    assert report["source"]["source_status_summary"]["items_without_resolution_command_exposure"] == 0
    assert report["source"]["source_status_summary"]["handoff_items_with_resolution_command_exposure"] == 13
    assert report["source"]["source_status_summary"]["handoff_items_without_resolution_command_exposure"] == 0
    assert report["summary"]["items_with_resolution_command_exposure"] == 13
    assert report["summary"]["items_without_resolution_command_exposure"] == 0
    assert sum(pending_by_category.values()) == report["summary"]["pending"]
    assert sum(resolved_by_category.values()) == report["summary"]["resolved"]
