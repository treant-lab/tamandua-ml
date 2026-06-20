import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"

if not (TOOLS / "validate_ml_contracts.py").exists():
    pytest.skip("requires monorepo tools/detection_validation", allow_module_level=True)

sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_unblock_validation_status as status  # noqa: E402


GOAL_SNAPSHOT = {
    "goal_complete": False,
    "completion_state": "partial_evidence",
    "goal_missing_requirements": 1,
    "goal_required_evidence_total": 2,
    "goal_present_required_evidence": 1,
    "goal_usable_required_evidence": 1,
    "goal_missing_required_evidence": 1,
    "goal_unusable_present_required_evidence": 0,
    "next_unproven_requirement_id": "wave1_governed_acquisition",
    "next_unproven_requirement_phase": "01-wave1-manifest-publication",
    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "missing_requirement_ids": ["wave1_governed_acquisition"],
    "evidence_status_summary": {
        "total_required_evidence": 2,
        "present_required_evidence": 1,
        "usable_required_evidence": 1,
        "missing_required_evidence": 1,
        "unusable_present_required_evidence": 0,
        "by_status": {"usable": 1, "missing": 1},
    },
    "next_unproven_requirement": {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    },
}


def test_artifact_blocker_requires_all_mapped_paths(monkeypatch) -> None:
    monkeypatch.setattr(status, "EVIDENCE_TARGETS", {"missing_example": ["missing-a.json", "missing-b.json"]})
    item = {
        "unblock_id": "ml-benchmark-unblock-001",
        "lane_id": "ML-1",
        "scope": "isolated_model",
        "parallel_group": "model-quality",
        "category": "artifact",
        "target": "missing_example",
        "blocker": "missing_example",
        "priority": 1,
    }

    result = status.evaluate_item(item, {})

    assert result["resolved"] is False
    assert result["evidence_paths"] == ["missing-a.json", "missing-b.json"]
    assert result["resolution_state"] == "pending"


def test_canonical_benchmark_targets_have_evidence_paths() -> None:
    targets = {
        "missing_candidate_onnx_metadata",
        "missing_ml1_model_contract",
        "missing_ml1_model_card",
        "ml1_model_contract_and_card",
        "ml2_pytorch_onnx_parity",
        "ml3_agent_onnx_parity",
        "ml4_service_benchmark",
        "ml5_pipeline_report",
        "ml5_tamandua_replay",
        "ml6_cross_time_holdout",
        "wave1_governed_acquisition",
        "wave1_sanitized_manifest",
    }

    for target in targets:
        assert status.EVIDENCE_TARGETS[target], target
        assert all(path.startswith("docs/benchmarks/runs/") for path in status.EVIDENCE_TARGETS[target])


def test_dependency_uses_gate_field(tmp_path, monkeypatch) -> None:
    gate = tmp_path / "gate.json"
    gate.write_text('{"ready_for_ml1_candidate": false, "blockers": ["missing_manifest"]}', encoding="utf-8")

    def fake_validate_contract(*_args):
        return "jsonschema+built-in"

    monkeypatch.setattr(
        status,
        "DEPENDENCY_GATES",
        {"wave2_ml1_readiness_blocked": (str(gate), "ready_for_ml1_candidate", Path("schema.json"), object())},
    )
    monkeypatch.setattr(
        status,
        "EVIDENCE_TARGETS",
        {"wave2_ml1_readiness_blocked": ["docs/benchmarks/runs/extra-evidence.json"]},
    )
    monkeypatch.setattr(status, "validate_contract", fake_validate_contract)
    item = {
        "unblock_id": "ml-benchmark-unblock-002",
        "lane_id": "ML-2",
        "scope": "onnx_parity",
        "parallel_group": "parity",
        "category": "dependency",
        "target": "wave2_ml1_readiness_blocked",
        "blocker": "wave2_ml1_readiness_blocked",
        "priority": 2,
    }

    result = status.evaluate_item(item, {})

    assert result["resolved"] is False
    assert sorted(result["evidence_paths"]) == sorted([str(gate), "docs/benchmarks/runs/extra-evidence.json"])
    assert "ready_for_ml1_candidate=False" in result["detail"]


def test_dependency_requires_gate_contract_validation(tmp_path, monkeypatch) -> None:
    gate = tmp_path / "gate.json"
    gate.write_text('{"ready_for_ml1_candidate": true, "blockers": []}', encoding="utf-8")

    def fake_validate_contract(*_args):
        raise status.ContractError("invalid readiness contract")

    monkeypatch.setattr(
        status,
        "DEPENDENCY_GATES",
        {"wave2_ml1_readiness_blocked": (str(gate), "ready_for_ml1_candidate", Path("schema.json"), object())},
    )
    monkeypatch.setattr(status, "validate_contract", fake_validate_contract)
    item = {
        "unblock_id": "ml-benchmark-unblock-002",
        "lane_id": "ML-2",
        "scope": "onnx_parity",
        "parallel_group": "parity",
        "category": "dependency",
        "target": "wave2_ml1_readiness_blocked",
        "blocker": "wave2_ml1_readiness_blocked",
        "priority": 2,
    }

    result = status.evaluate_item(item, {})

    assert result["resolved"] is False
    assert result["primary_resolved"] is False
    assert "dependency gate contract invalid" in result["detail"]


def test_env_rejects_placeholder() -> None:
    item = {
        "unblock_id": "ml-benchmark-unblock-020",
        "lane_id": "ML-4",
        "scope": "service_api",
        "parallel_group": "service",
        "category": "env",
        "target": "TAMANDUA_ML_API_KEY",
        "blocker": "missing_env:TAMANDUA_ML_API_KEY",
        "priority": 20,
    }

    result = status.evaluate_item(item, {"TAMANDUA_ML_API_KEY": "<ml-service-api-key>"})

    assert result["resolved"] is False
    assert result["detail"] == "env present=False: TAMANDUA_ML_API_KEY"


def test_env_accepts_non_placeholder() -> None:
    item = {
        "unblock_id": "ml-benchmark-unblock-021",
        "lane_id": "ML-6",
        "scope": "cross_time_holdout",
        "parallel_group": "holdout",
        "category": "env",
        "target": "TAMANDUA_ML_TRAINING_CUTOFF",
        "blocker": "missing_env:TAMANDUA_ML_TRAINING_CUTOFF",
        "priority": 21,
    }

    result = status.evaluate_item(item, {"TAMANDUA_ML_TRAINING_CUTOFF": "2026-06-01T00:00:00Z"})

    assert result["resolved"] is True
    assert result["resolution_state"] == "resolved"


def test_build_report_includes_source_status_summary(monkeypatch) -> None:
    queue = {
        "source": {"source_status_summary": dict(GOAL_SNAPSHOT)},
        "items": [
            {
                "unblock_id": "ml-benchmark-unblock-020",
                "lane_id": "ML-4",
                "scope": "service_api",
                "parallel_group": "service",
                "category": "env",
                "target": "TAMANDUA_ML_API_KEY",
                "blocker": "missing_env:TAMANDUA_ML_API_KEY",
                "priority": 20,
            }
        ]
    }

    def fake_validate_contract(*_args):
        return "jsonschema+built-in"

    def fake_load_json(path):
        if str(path).endswith("consistency.json"):
            return {
                "consistent": True,
                "source_status_summary": {"validation_commands_preserved": True},
                "summary": {"upstream_ready_validation_only": 1, "upstream_blocked": 5},
            }
        if str(path).endswith("next-operator.json"):
            return {
                "operator_decision": {
                    "publication_decision": "hold_do_not_push",
                    "ready_for_guarded_execution": False,
                    "blockers": ["wave1_real_evidence_missing"],
                }
            }
        if str(path).endswith("agent-smoke.json"):
            return {
                "operator_decision": {"decision": "no_go"},
                "agent_smoke_context": {"smoke_agent_side_evidence_unblocks_production": False},
                "source_status_summary": {"agent_smoke_evidence_valid": True},
            }
        return queue

    monkeypatch.setattr(status, "validate_contract", fake_validate_contract)
    monkeypatch.setattr(status, "load_json", fake_load_json)

    report = status.build_report(
        report_id="unit",
        queue_path=Path("queue.json"),
        bundle_path=Path("bundle.json"),
        consistency_path=Path("consistency.json"),
        next_gate_authorization_packet=Path("next-gate.json"),
        next_operator_packet=Path("next-operator.json"),
        ml2_ml3_agent_smoke_go_no_go=Path("agent-smoke.json"),
        environ={},
    )

    source_summary = report["source"]["source_status_summary"]
    assert source_summary["queue_validated"] is True
    assert source_summary["handoff_bundle_validated"] is True
    assert source_summary["handoff_consistency_validated"] is True
    assert source_summary["handoff_consistency_passed"] is True
    assert source_summary["handoff_validation_commands_preserved"] is True
    assert source_summary["source_queue_items"] == 1
    assert source_summary["pending_items"] == 1
    assert source_summary["pending_by_category"] == {"dependency": 0, "artifact": 0, "env": 1, "other": 0}
    assert source_summary["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["contract_packets_all_validated"] is True
    assert source_summary["contract_packets_validated"] == 3
    assert source_summary["next_operator_publication_decision"] == "hold_do_not_push"
    assert source_summary["ml2_ml3_agent_smoke_unblocks_production"] is False
    assert source_summary["contract_packet_coverage"]["next_operator_blocker_count"] == 1
    assert source_summary["pending_item_ids"] == ["ml-benchmark-unblock-020"]
    assert report["summary"]["pending_by_category"] == {"dependency": 0, "artifact": 0, "env": 1, "other": 0}
    assert report["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert report["summary"]["contract_packets_all_validated"] is True
    assert report["summary"]["next_operator_publication_decision"] == "hold_do_not_push"
