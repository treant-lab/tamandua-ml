from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_critical_path_handoff_consistency as consistency  # noqa: E402


GOAL_SUMMARY = {
    "goal_complete": False,
    "completion_state": "incomplete",
    "goal_missing_requirements": 1,
    "goal_required_evidence_total": 1,
    "goal_present_required_evidence": 0,
    "goal_usable_required_evidence": 0,
    "goal_missing_required_evidence": 1,
    "goal_unusable_present_required_evidence": 0,
    "goal_ready": False,
    "next_unproven_requirement_id": "wave1_governed_acquisition",
    "next_unproven_requirement_phase": "01-wave1-manifest-publication",
    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "missing_requirement_ids": ["wave1_governed_acquisition"],
    "evidence_status_summary": {"missing": 1},
    "next_unproven_requirement": {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": ["manifest_publish_receipt_incomplete"],
        "required_evidence": ["docs/benchmarks/runs/receipt.json"],
        "missing_or_unusable_evidence": ["docs/benchmarks/runs/receipt.json"],
    },
}


def write_inputs(tmp_path: Path, *, stale: bool = False, source_mismatch: bool = False) -> tuple[Path, Path]:
    critical_path = tmp_path / "20260604T-ml-benchmark-critical-path.json"
    bundle_path = tmp_path / "20260604T-ml-benchmark-critical-path-handoff-bundle.json"
    handoff_dir = tmp_path / "20260604T-ml-benchmark-critical-path.handoff"
    handoff_dir.mkdir()
    handoff_file = handoff_dir / "01-step.md"
    validation = "python apps\\tamandua_ml\\scripts\\ml_benchmark_critical_path.py"
    validation_sha = hashlib.sha256(validation.encode("utf-8")).hexdigest()
    expected = "Expected evidence path(s): `docs/benchmarks/runs/receipt.json`"
    handoff_file.write_text(
        "\n".join([
            "# Critical Step 1: manifest_publish_receipt_incomplete",
            "Phase: `01-wave1-manifest-publication`",
            "Target: `manifest_publish_receipt_incomplete`",
            "Pending items: `ml-benchmark-unblock-001`",
            "Impacted lanes: `ML-1`",
            "No-execution critical-path handoff.",
            "first gate",
            expected,
            "## Evidence Status",
            "## Resolution Plan",
            validation,
            validation_sha,
        ]),
        encoding="utf-8",
    )
    critical_path.write_text(
        json.dumps({
            "critical_path": [{
                "step": 1,
                "phase": "01-wave1-manifest-publication",
                "category": "dependency",
                "target": "manifest_publish_receipt_incomplete",
                "pending_item_ids": ["ml-benchmark-unblock-001"],
                "impacted_lanes": ["ML-1"],
                "evidence_paths": ["docs/benchmarks/runs/receipt.json"],
                "why_now": "first gate",
            }],
            "source": {"source_status_summary": GOAL_SUMMARY},
            "summary": {
                **GOAL_SUMMARY,
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "pending_by_category": {"dependency": 1, "artifact": 0, "env": 0, "other": 0},
                "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
            },
        }),
        encoding="utf-8",
    )
    bundle_path.write_text(
        json.dumps({
            "source": {
                "benchmark_critical_path": str(tmp_path / "other-critical-path.json") if source_mismatch else str(critical_path),
                "source_critical_path_summary": {
                    **GOAL_SUMMARY,
                    "benchmark_critical_path_validated": True,
                    "critical_path_steps": 1,
                    "handoff_files": 1,
                    "readme_written": True,
                    "handoff_pending_item_ids": ["ml-benchmark-unblock-001"],
                    "pending_by_category": {"dependency": 1, "artifact": 0, "env": 0, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "lanes_impacted": 1,
                    "validation_command_count": 1,
                    "validation_commands_are_validation_only": True,
                },
            },
            "summary": {
                **GOAL_SUMMARY,
                "upstream_ready_validation_only": 1,
                "upstream_blocked": 5,
                "pending_by_category": {"dependency": 1, "artifact": 0, "env": 0, "other": 0},
                "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
            },
            "handoff_files": [{
                "step": 2 if stale else 1,
                "phase": "01-wave1-manifest-publication",
                "category": "dependency",
                "target": "manifest_publish_receipt_incomplete",
                "pending_item_ids": ["ml-benchmark-unblock-001"],
                "impacted_lanes": ["ML-1"],
                "path": str(handoff_file),
                "expected_evidence": expected,
                "validation_command": validation,
                "validation_command_sha256": validation_sha,
            }]
        }),
        encoding="utf-8",
    )
    return critical_path, bundle_path


def test_build_report_passes_when_bundle_matches_critical_path(tmp_path: Path, monkeypatch) -> None:
    critical_path, bundle_path = write_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", critical_path=critical_path, bundle_path=bundle_path)

    assert report["consistent"] is True
    assert report["summary"]["critical_path_steps"] == 1
    assert report["summary"]["handoff_files"] == 1
    assert report["summary"]["source_mismatches"] == 0
    assert report["source_status_summary"]["critical_path_validated"] is True
    assert report["source_status_summary"]["handoff_bundle_validated"] is True
    assert report["source_status_summary"]["check_count"] == 12
    assert report["source_status_summary"]["handoff_evidence_items_match_critical_path"] is True
    assert report["source_status_summary"]["validation_command_hashes_match"] is True
    assert report["source_status_summary"]["failed_checks"] == 0
    assert report["source_status_summary"]["category_rollups_match"] is True
    assert report["source_status_summary"]["upstream_summary_matches"] is True
    assert report["source_status_summary"]["upstream_ready_validation_only"] == 1
    assert report["source_status_summary"]["upstream_blocked"] == 5
    assert report["summary"]["pending_by_category"] == {"dependency": 1, "artifact": 0, "env": 0, "other": 0}
    assert report["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert report["summary"]["command_hash_mismatches"] == 0


def test_build_report_fails_when_validation_command_hash_drifts(tmp_path: Path, monkeypatch) -> None:
    critical_path, bundle_path = write_inputs(tmp_path)
    payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    payload["handoff_files"][0]["validation_command_sha256"] = "0" * 64
    bundle_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", critical_path=critical_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "critical_path_handoff_command_hash_mismatch" in report["blockers"]
    assert report["summary"]["command_hash_mismatches"] == 1
    assert report["source_status_summary"]["validation_command_hashes_match"] is False


def test_build_report_fails_when_bundle_has_stale_step(tmp_path: Path, monkeypatch) -> None:
    critical_path, bundle_path = write_inputs(tmp_path, stale=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", critical_path=critical_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "missing_critical_path_handoff_files" in report["blockers"]
    assert report["source_status_summary"]["all_critical_steps_have_handoffs"] is False


def test_build_report_fails_when_bundle_source_points_to_other_critical_path(tmp_path: Path, monkeypatch) -> None:
    critical_path, bundle_path = write_inputs(tmp_path, source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", critical_path=critical_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "critical_path_handoff_bundle_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["bundle_source_matches_critical_path"] is False
