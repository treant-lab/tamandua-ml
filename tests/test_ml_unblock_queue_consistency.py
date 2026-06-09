from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_unblock_queue_consistency as consistency  # noqa: E402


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


def write_inputs(
    tmp_path: Path,
    *,
    stale: bool = False,
    source_mismatch: bool = False,
) -> tuple[Path, Path, Path]:
    dispatch_path = tmp_path / "20260604T-ml-parallel-work-packages.json"
    queue_path = tmp_path / "20260604T-ml-unblock-queue.json"
    audit_path = tmp_path / "20260604T-ml-platform-readiness-audit.json"
    dispatch = {
        "api_version": "tamandua.io/ml-parallel-work-packages/v1",
        "kind": "MLParallelWorkPackages",
        "source": {"source_status_summary": dict(GOAL_SNAPSHOT)},
        "summary": {
            "ready_validation_only": 1,
            "blocked": 5,
            **GOAL_SNAPSHOT,
        },
        "claims": [
            {
                "claim_id": "ml-ml4_live_service_benchmark",
                "blockers": ["missing_env:TAMANDUA_ML_API_KEY"],
            }
        ]
    }
    queue = {
        "source": {
            "parallel_work_packages": str(tmp_path / "other-dispatch.json") if source_mismatch else str(dispatch_path),
            "platform_readiness_audit": str(tmp_path / "other-audit.json") if source_mismatch else str(audit_path),
            "source_status_summary": {
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "items_from_blocked_claims": 1,
                "items_without_command_exposure": 1,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "items_from_blocked_claims": 1,
            "items_without_command_exposure": 1,
            **GOAL_SNAPSHOT,
        },
        "items": [
            {
                "claim_id": "ml-ml4_live_service_benchmark",
                "blocker": "missing_env:TAMANDUA_ML_API_KEY" if not stale else "missing_env:OTHER",
            }
        ]
    }
    dispatch_path.write_text(json.dumps(dispatch), encoding="utf-8")
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    audit_path.write_text(json.dumps({"blockers": []}), encoding="utf-8")
    return dispatch_path, queue_path, audit_path


def test_build_report_passes_when_queue_covers_dispatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, queue_path, audit_path = write_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        dispatch_path=dispatch_path,
        queue_path=queue_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is True
    assert report["summary"]["dispatch_blockers"] == 1
    assert report["summary"]["queue_items"] == 1
    assert report["summary"]["source_mismatches"] == 0
    source_summary = report["source_status_summary"]
    assert source_summary["dispatch_valid"] is True
    assert source_summary["unblock_queue_valid"] is True
    assert source_summary["platform_readiness_audit_valid"] is True
    assert source_summary["all_dispatch_blockers_queued"] is True
    assert source_summary["upstream_summary_matches"] is True
    assert source_summary["queue_items_blocked_without_command_exposure"] is True
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["check_count"] == 10
    assert source_summary["failed_checks"] == 0
    assert source_summary["consistent"] is True
    assert report["summary"]["items_from_blocked_claims"] == 1
    assert report["summary"]["items_without_command_exposure"] == 1


def test_build_report_fails_on_stale_queue_item(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, queue_path, audit_path = write_inputs(tmp_path, stale=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        dispatch_path=dispatch_path,
        queue_path=queue_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert "stale_unblock_queue_items" in report["blockers"]


def test_build_report_fails_on_queue_source_mismatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, queue_path, audit_path = write_inputs(tmp_path, source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        dispatch_path=dispatch_path,
        queue_path=queue_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 2
    assert "unblock_queue_dispatch_source_mismatch" in report["blockers"]
    assert "unblock_queue_platform_audit_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["queue_source_matches_dispatch"] is False
    assert report["source_status_summary"]["queue_source_matches_platform_audit"] is False


def test_build_report_fails_on_command_exposure_summary_mismatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, queue_path, audit_path = write_inputs(tmp_path)
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    queue["summary"]["items_without_command_exposure"] = 0
    queue["source"]["source_status_summary"]["items_without_command_exposure"] = 0
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        dispatch_path=dispatch_path,
        queue_path=queue_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert "unblock_queue_command_exposure_mismatch" in report["blockers"]
    assert report["source_status_summary"]["queue_items_blocked_without_command_exposure"] is False
