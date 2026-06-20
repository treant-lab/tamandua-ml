from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_unblock_validation_status_consistency as consistency  # noqa: E402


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


def write_inputs(tmp_path: Path, *, stale: bool = False, summary_bad: bool = False) -> tuple[Path, Path, Path]:
    queue_path = tmp_path / "20260604T-ml-benchmark-unblock-queue.json"
    status_path = tmp_path / "20260620T1935Z-ml-benchmark-unblock-validation-status-contract-packets.json"
    handoff_path = tmp_path / "20260604T-ml-benchmark-unblock-handoff-consistency.json"
    queue = {
        "source": {"source_status_summary": dict(GOAL_SNAPSHOT)},
        "summary": {"upstream_ready_validation_only": 1, "upstream_blocked": 5},
        "items": [
            {
                "unblock_id": "ml-benchmark-unblock-001",
                "lane_id": "ML-1",
                "scope": "isolated_model",
                "parallel_group": "model-quality",
                "category": "artifact",
                "target": "missing_canonical_dataset_manifest",
                "blocker": "missing_canonical_dataset_manifest",
                "priority": 1,
            }
        ]
    }
    status_items = [] if stale else [
        {
            "unblock_id": "ml-benchmark-unblock-001",
            "lane_id": "ML-1",
            "scope": "isolated_model",
            "parallel_group": "model-quality",
            "category": "artifact",
            "target": "missing_canonical_dataset_manifest",
            "blocker": "missing_canonical_dataset_manifest",
            "priority": 1,
            "resolved": False,
            "evidence_paths": ["docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"],
        }
    ]
    status = {
        "source": {
            "benchmark_unblock_queue": str(queue_path),
            "benchmark_unblock_queue_validation": "jsonschema+built-in",
            "benchmark_unblock_handoff_bundle": str(tmp_path / "20260604T-ml-benchmark-unblock-handoff-bundle.json"),
            "benchmark_unblock_handoff_bundle_validation": "jsonschema+built-in",
            "benchmark_unblock_handoff_consistency": str(handoff_path),
            "benchmark_unblock_handoff_consistency_validation": "jsonschema+built-in",
            "source_status_summary": {
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "contract_packets_all_validated": True,
                "contract_packets_validated": 3,
                "next_operator_publication_decision": "hold_do_not_push",
                "ml2_ml3_agent_smoke_unblocks_production": False,
                "handoff_validation_commands_preserved": True,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "total_items": 2 if summary_bad else len(status_items),
            "resolved": 0,
            "pending": len(status_items),
            "pending_by_category": {"dependency": 0, "artifact": len(status_items), "env": 0, "other": 0},
            "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
            "dependency_pending": 0,
            "artifact_pending": len(status_items),
            "env_pending": 0,
            "unknown_evidence_targets": 0,
            "items_with_resolution_command_exposure": 0,
            "items_without_resolution_command_exposure": len(status_items),
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "contract_packets_all_validated": True,
            "contract_packets_validated": 3,
            "next_operator_publication_decision": "hold_do_not_push",
            "ml2_ml3_agent_smoke_unblocks_production": False,
        },
        "items": status_items,
    }
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    status_path.write_text(json.dumps(status), encoding="utf-8")
    handoff_path.write_text(
        json.dumps(
            {
                "consistent": True,
                "source_status_summary": {
                    "validation_commands_preserved": True,
                    **GOAL_SNAPSHOT,
                },
                "summary": {
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "missing_handoffs": 0,
                    "stale_handoffs": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    return queue_path, status_path, handoff_path


def test_build_report_passes_when_status_matches_queue(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, handoff_path = write_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        handoff_consistency_path=handoff_path,
    )

    assert report["consistent"] is True
    assert report["summary"]["queue_items"] == 1
    assert report["summary"]["status_items"] == 1
    assert report["summary"]["pending_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert report["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert report["source_status_summary"]["queue_validated"] is True
    assert report["source_status_summary"]["status_validated"] is True
    assert report["source_status_summary"]["check_count"] == 14
    assert report["source_status_summary"]["failed_checks"] == 0
    assert report["source_status_summary"]["upstream_summary_matches"] is True
    assert report["source_status_summary"]["status_preserves_handoff_coverage"] is True
    assert report["source_status_summary"]["status_preserves_validation_command_proof"] is True
    assert report["summary"]["missing_handoffs"] == 0
    assert report["summary"]["stale_handoffs"] == 0
    assert report["source_status_summary"]["upstream_ready_validation_only"] == 1
    assert report["source_status_summary"]["upstream_blocked"] == 5
    assert report["source_status_summary"]["status_preserves_contract_packet_coverage"] is True
    assert report["source_status_summary"]["contract_packets_validated"] == 3
    assert report["source_status_summary"]["next_operator_publication_decision"] == "hold_do_not_push"
    assert report["source_status_summary"]["ml2_ml3_agent_smoke_unblocks_production"] is False
    assert report["source_status_summary"]["pending_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert report["source_status_summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert report["summary"]["contract_packets_all_validated"] is True


def test_build_report_fails_when_status_drops_validation_command_proof(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, handoff_path = write_inputs(tmp_path)
    status_payload = json.loads(status_path.read_text(encoding="utf-8"))
    status_payload["source"]["source_status_summary"]["handoff_validation_commands_preserved"] = False
    status_path.write_text(json.dumps(status_payload), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        handoff_consistency_path=handoff_path,
    )

    assert report["consistent"] is False
    assert "benchmark_unblock_validation_command_proof_mismatch" in report["blockers"]
    assert report["source_status_summary"]["status_preserves_validation_command_proof"] is False


def test_build_report_fails_when_status_missing_queue_item(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, handoff_path = write_inputs(tmp_path, stale=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        handoff_consistency_path=handoff_path,
    )

    assert report["consistent"] is False
    assert "missing_benchmark_unblock_validation_status_items" in report["blockers"]
    assert report["source_status_summary"]["all_queue_items_have_status"] is False


def test_build_report_fails_when_status_summary_is_stale(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, handoff_path = write_inputs(tmp_path, summary_bad=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        handoff_consistency_path=handoff_path,
    )

    assert report["consistent"] is False
    assert "benchmark_unblock_validation_status_summary_mismatch" in report["blockers"]
    assert report["source_status_summary"]["status_summary_matches_items"] is False


def test_build_report_fails_when_status_source_points_to_other_queue(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, handoff_path = write_inputs(tmp_path)
    status_payload = json.loads(status_path.read_text(encoding="utf-8"))
    status_payload["source"]["benchmark_unblock_queue"] = str(tmp_path / "other-queue.json")
    status_path.write_text(json.dumps(status_payload), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        handoff_consistency_path=handoff_path,
    )

    assert report["consistent"] is False
    assert "benchmark_unblock_validation_status_queue_source_mismatch" in report["blockers"]


def test_build_report_fails_when_handoff_consistency_reports_missing_handoffs(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, handoff_path = write_inputs(tmp_path)
    handoff_payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    handoff_payload["consistent"] = False
    handoff_payload["summary"]["missing_handoffs"] = 1
    handoff_path.write_text(json.dumps(handoff_payload), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        handoff_consistency_path=handoff_path,
    )

    assert report["consistent"] is False
    assert "benchmark_unblock_validation_status_handoff_coverage_mismatch" in report["blockers"]
    assert report["source_status_summary"]["status_preserves_handoff_coverage"] is False
