from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_unblock_validation_status_consistency as consistency  # noqa: E402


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
    queue_source_mismatch: bool = False,
    audit_source_mismatch: bool = False,
) -> tuple[Path, Path, Path]:
    queue_path = tmp_path / "20260604T-ml-unblock-queue.json"
    status_path = tmp_path / "20260604T-ml-unblock-validation-status.json"
    audit_path = tmp_path / "20260604T-ml-platform-readiness-audit.json"
    blocker = "ml2_ml3_parity:wave2_ml1_readiness_blocked"
    queue = {
        "source": {"source_status_summary": dict(GOAL_SNAPSHOT)},
        "summary": {
            "items_from_blocked_claims": 1,
            "items_without_command_exposure": 1,
            "items_with_resolution_command_exposure": 0,
            "items_without_resolution_command_exposure": 1,
        },
        "items": [
            {
                "unblock_id": "ml-unblock-001",
                "readiness_blockers": [blocker],
            }
        ]
    }
    status = {
        "source": {
            "unblock_queue": str(tmp_path / "other-queue.json") if queue_source_mismatch else str(queue_path),
            "platform_readiness_audit": str(tmp_path / "other-audit.json") if audit_source_mismatch else str(audit_path),
            "source_status_summary": {
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "all_status_items_have_handoffs": True,
                "items_from_blocked_claims": 1,
                "items_without_command_exposure": 1,
                "items_with_resolution_command_exposure": 0,
                "items_without_resolution_command_exposure": 1,
                "handoff_items_from_blocked_claims": 1,
                "handoff_items_without_command_exposure": 1,
                "handoff_items_with_resolution_command_exposure": 0,
                "handoff_items_without_resolution_command_exposure": 1,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "missing_handoff_ids": 0,
            "items_from_blocked_claims": 1,
            "items_without_command_exposure": 1,
            "items_with_resolution_command_exposure": 0,
            "items_without_resolution_command_exposure": 1,
            "handoff_items_from_blocked_claims": 1,
            "handoff_items_without_command_exposure": 1,
            "handoff_items_with_resolution_command_exposure": 0,
            "handoff_items_without_resolution_command_exposure": 1,
        },
        "items": [
            {
                "unblock_id": "ml-unblock-001",
                "readiness_blockers": [blocker],
                "readiness_blockers_active": [] if stale else [blocker],
            }
        ]
    }
    audit = {"blockers": [blocker]}
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    status_path.write_text(json.dumps(status), encoding="utf-8")
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    return queue_path, status_path, audit_path


def test_build_report_passes_when_status_matches_audit(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, audit_path = write_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is True
    assert report["summary"]["source_mismatches"] == 0
    assert report["summary"]["active_readiness_blockers_expected"] == 1
    assert report["summary"]["active_readiness_blockers_reported"] == 1
    assert report["source_status_summary"]["consistent"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source_status_summary"]["status_items"] == report["summary"]["status_items"]
    assert report["source_status_summary"]["pending_by_category"] == report["summary"]["pending_by_category"]
    assert report["source_status_summary"]["resolved_by_category"] == report["summary"]["resolved_by_category"]
    assert report["source_status_summary"]["upstream_summary_matches"] is True
    assert report["source_status_summary"]["status_preserves_handoff_coverage"] is True
    assert report["summary"]["missing_handoff_ids"] == 0
    assert report["source_status_summary"]["upstream_ready_validation_only"] == 1
    assert report["source_status_summary"]["upstream_blocked"] == 5
    assert report["source_status_summary"]["status_preserves_blocked_no_command_counts"] is True
    assert report["source_status_summary"]["status_preserves_resolution_command_counts"] is True
    assert report["source_status_summary"]["items_from_blocked_claims"] == 1
    assert report["source_status_summary"]["items_without_command_exposure"] == 1
    assert report["source_status_summary"]["handoff_items_from_blocked_claims"] == 1
    assert report["source_status_summary"]["handoff_items_without_command_exposure"] == 1
    assert report["source_status_summary"]["items_with_resolution_command_exposure"] == 0
    assert report["source_status_summary"]["items_without_resolution_command_exposure"] == 1
    assert report["source_status_summary"]["handoff_items_with_resolution_command_exposure"] == 0
    assert report["source_status_summary"]["handoff_items_without_resolution_command_exposure"] == 1
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5


def test_build_report_fails_when_status_active_blockers_are_stale(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, audit_path = write_inputs(tmp_path, stale=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert "active_readiness_blockers_mismatch" in report["blockers"]
    assert report["source_status_summary"]["consistent"] is False
    assert report["source_status_summary"]["active_readiness_blockers_match_audit"] is False


def test_build_report_fails_when_status_source_points_to_other_queue(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, audit_path = write_inputs(tmp_path, queue_source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "unblock_validation_status_queue_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["source_mismatches"] == 1
    assert report["source_status_summary"]["status_source_matches_queue"] is False


def test_build_report_fails_when_status_source_points_to_other_audit(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, audit_path = write_inputs(tmp_path, audit_source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "unblock_validation_status_platform_audit_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["source_mismatches"] == 1
    assert report["source_status_summary"]["status_source_matches_platform_audit"] is False


def test_build_report_fails_when_status_loses_handoff_coverage(tmp_path: Path, monkeypatch) -> None:
    queue_path, status_path, audit_path = write_inputs(tmp_path)
    status_payload = json.loads(status_path.read_text(encoding="utf-8"))
    status_payload["summary"]["missing_handoff_ids"] = 1
    status_payload["source"]["source_status_summary"]["all_status_items_have_handoffs"] = False
    status_path.write_text(json.dumps(status_payload), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        queue_path=queue_path,
        status_path=status_path,
        platform_audit_path=audit_path,
    )

    assert report["consistent"] is False
    assert "unblock_validation_status_handoff_coverage_mismatch" in report["blockers"]
    assert report["source_status_summary"]["status_preserves_handoff_coverage"] is False
