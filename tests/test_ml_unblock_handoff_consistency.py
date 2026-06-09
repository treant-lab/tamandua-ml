from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_unblock_handoff_consistency as consistency  # noqa: E402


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


def write_inputs(tmp_path: Path, *, source_mismatch: bool = False) -> tuple[Path, Path]:
    queue_path = tmp_path / "20260604T-ml-unblock-queue.json"
    bundle_path = tmp_path / "20260604T-ml-unblock-handoff-bundle.json"
    handoff_dir = tmp_path / "20260604T-ml-unblock-queue.handoff"
    handoff_dir.mkdir()
    handoff = handoff_dir / "ml-unblock-001-env-token.md"
    validation_command = "if (-not $env:TAMANDUA_ML_API_KEY) { throw 'missing' }"
    validation_command_sha = hashlib.sha256(validation_command.encode("utf-8")).hexdigest()
    expected_evidence = "Non-placeholder `TAMANDUA_ML_API_KEY` is set in the isolated operator environment before dependent launch."
    readiness_evidence_paths = [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
    ]
    handoff.write_text(
        "\n".join(
            [
                "ml-unblock-001",
                "ml-ml4_live_service_benchmark",
                "ml4_live_service_benchmark",
                "ml-service",
                "service",
                "env",
                "TAMANDUA_ML_API_KEY",
                "missing_env:TAMANDUA_ML_API_KEY",
                expected_evidence,
                validation_command,
                validation_command_sha,
                *readiness_evidence_paths,
            ]
        ),
        encoding="utf-8",
    )
    queue = {
        "source": {
            "source_status_summary": {
                "dependency": 0,
                "artifact": 0,
                "env": 1,
                "other": 0,
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "items_from_blocked_claims": 1,
                "items_without_command_exposure": 1,
                "items_with_resolution_command_exposure": 0,
                "items_without_resolution_command_exposure": 1,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "total_items": 1,
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "dependency": 0,
            "artifact": 0,
            "env": 1,
            "other": 0,
            "items_from_blocked_claims": 1,
            "items_without_command_exposure": 1,
            "items_with_resolution_command_exposure": 0,
            "items_without_resolution_command_exposure": 1,
        },
        "items": [
            {
                "unblock_id": "ml-unblock-001",
                "claim_id": "ml-ml4_live_service_benchmark",
                "package_id": "ml4_live_service_benchmark",
                "wave": 2,
                "owner_role": "ml-service",
                "parallel_group": "service",
                "category": "env",
                "target": "TAMANDUA_ML_API_KEY",
                "blocker_status": "missing_env",
                "blocker": "missing_env:TAMANDUA_ML_API_KEY",
                "description": "Set env.",
                "resolution_state": "pending",
                "priority": 1,
            }
        ]
    }
    bundle = {
        "source": {
            "unblock_queue": str(tmp_path / "other-queue.json") if source_mismatch else str(queue_path),
            "source_queue_summary": {
                "dependency": 0,
                "artifact": 0,
                "env": 1,
                "other": 0,
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "items_from_blocked_claims": 1,
                "items_without_command_exposure": 1,
                "items_with_resolution_command_exposure": 0,
                "items_without_resolution_command_exposure": 1,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "total_handoff_files": 1,
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "dependency": 0,
            "artifact": 0,
            "env": 1,
            "other": 0,
            "items_from_blocked_claims": 1,
            "items_without_command_exposure": 1,
            "items_with_resolution_command_exposure": 0,
            "items_without_resolution_command_exposure": 1,
        },
        "handoff_files": [
            {
                "unblock_id": "ml-unblock-001",
                "claim_id": "ml-ml4_live_service_benchmark",
                "package_id": "ml4_live_service_benchmark",
                "wave": 2,
                "owner_role": "ml-service",
                "parallel_group": "service",
                "category": "env",
                "target": "TAMANDUA_ML_API_KEY",
                "priority": 1,
                "path": str(handoff),
                "expected_evidence": expected_evidence,
                "validation_command": validation_command,
                "validation_command_sha256": validation_command_sha,
                "readiness_evidence_paths": readiness_evidence_paths,
            }
        ]
    }
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    return queue_path, bundle_path


def test_build_report_passes_when_queue_and_handoff_match(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is True
    assert report["blockers"] == []
    assert report["summary"]["queue_items"] == 1
    assert report["summary"]["source_mismatches"] == 0
    source_summary = report["source_status_summary"]
    assert source_summary["unblock_queue_valid"] is True
    assert source_summary["unblock_handoff_bundle_valid"] is True
    assert source_summary["bundle_source_matches_queue"] is True
    assert source_summary["category_rollups_match"] is True
    assert source_summary["upstream_summary_matches"] is True
    assert source_summary["validation_command_hashes_match"] is True
    assert source_summary["handoffs_preserve_blocked_no_command_counts"] is True
    assert source_summary["handoffs_preserve_resolution_command_counts"] is True
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["items_from_blocked_claims"] == 1
    assert source_summary["items_without_command_exposure"] == 1
    assert source_summary["handoff_items_from_blocked_claims"] == 1
    assert source_summary["handoff_items_without_command_exposure"] == 1
    assert source_summary["items_with_resolution_command_exposure"] == 0
    assert source_summary["items_without_resolution_command_exposure"] == 1
    assert source_summary["handoff_items_with_resolution_command_exposure"] == 0
    assert source_summary["handoff_items_without_resolution_command_exposure"] == 1
    assert source_summary["check_count"] == 13
    assert source_summary["failed_checks"] == 0
    assert source_summary["field_mismatches"] == 0
    assert source_summary["command_hash_mismatches"] == 0
    assert source_summary["content_mismatches"] == 0
    assert source_summary["consistent"] is True
    assert report["summary"]["pending_by_category"] == {"dependency": 0, "artifact": 0, "env": 1, "other": 0}
    assert report["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}


def test_build_report_fails_on_missing_markdown_content(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    Path(bundle["handoff_files"][0]["path"]).write_text("missing fields", encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "unblock_handoff_content_mismatch" in report["blockers"]


def test_build_report_fails_when_markdown_omits_readiness_evidence_path(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    handoff_path = Path(bundle["handoff_files"][0]["path"])
    handoff_path.write_text(
        handoff_path.read_text(encoding="utf-8").replace(
            "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
            "",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "unblock_handoff_content_mismatch" in report["blockers"]
    assert "20260604T-ml-wave1-acceptance-checklist.json" in next(
        check["detail"] for check in report["checks"] if check["name"] == "handoff_markdown_matches_manifest"
    )


def test_build_report_fails_when_validation_command_hash_drifts(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["handoff_files"][0]["validation_command_sha256"] = "0" * 64
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "unblock_handoff_validation_command_hash_mismatch" in report["blockers"]
    assert report["summary"]["command_hash_mismatches"] == 1
    assert report["source_status_summary"]["validation_command_hashes_match"] is False


def test_build_report_fails_when_bundle_source_points_to_other_queue(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path, source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "unblock_handoff_bundle_queue_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["bundle_source_matches_queue"] is False


def test_build_report_fails_when_category_rollups_drift(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["summary"]["env"] = 0
    bundle["summary"]["artifact"] = 1
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "unblock_category_rollup_mismatch" in report["blockers"]
    assert report["source_status_summary"]["category_rollups_match"] is False


def test_build_report_fails_when_handoff_command_exposure_counts_drift(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["summary"]["items_without_command_exposure"] = 0
    bundle["source"]["source_queue_summary"]["items_without_command_exposure"] = 0
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "unblock_handoff_command_exposure_mismatch" in report["blockers"]
    assert report["source_status_summary"]["handoffs_preserve_blocked_no_command_counts"] is False
