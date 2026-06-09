from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_unblock_handoff_consistency as consistency  # noqa: E402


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
    queue_path = tmp_path / "20260604T-ml-benchmark-unblock-queue.json"
    bundle_path = tmp_path / "20260604T-ml-benchmark-unblock-handoff-bundle.json"
    handoff_dir = tmp_path / "20260604T-ml-benchmark-unblock-queue.handoff"
    handoff_dir.mkdir()
    handoff = handoff_dir / "ml-benchmark-unblock-001.md"
    validation_command = "python apps\\tamandua_ml\\scripts\\ml_benchmark_execution_matrix.py"
    validation_command_sha = hashlib.sha256(validation_command.encode("utf-8")).hexdigest()
    expected_evidence = "Benchmark evidence exists."
    readiness_evidence_paths = [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
    ]
    handoff.write_text(
        "\n".join(
            [
                "ml-benchmark-unblock-001",
                "ML-1",
                "isolated_model",
                "model-quality",
                "artifact",
                "missing_canonical_dataset_manifest",
                "missing_canonical_dataset_manifest",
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
                "dependency_items": 0,
                "artifact_items": 1,
                "env_items": 0,
                "other_items": 0,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "total_items": 1,
            "dependency": 0,
            "artifact": 1,
            "env": 0,
            "other": 0,
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "validation_command_count": 1,
            "validation_only_commands": 1,
        },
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
    bundle = {
        "source": {
            "benchmark_unblock_queue": str(tmp_path / "other-queue.json") if source_mismatch else str(queue_path),
            "source_status_summary": {
                "dependency": 0,
                "artifact": 1,
                "env": 0,
                "other": 0,
                "validation_command_count": 1,
                "validation_only_commands": 1,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "total_handoff_files": 1,
            "dependency": 0,
            "artifact": 1,
            "env": 0,
            "other": 0,
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "validation_command_count": 1,
            "validation_only_commands": 1,
        },
        "handoff_files": [
            {
                "unblock_id": "ml-benchmark-unblock-001",
                "lane_id": "ML-1",
                "scope": "isolated_model",
                "parallel_group": "model-quality",
                "category": "artifact",
                "target": "missing_canonical_dataset_manifest",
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
    assert report["source_status_summary"]["queue_validated"] is True
    assert report["source_status_summary"]["bundle_validated"] is True
    assert report["source_status_summary"]["category_rollups_match"] is True
    assert report["source_status_summary"]["validation_command_hashes_match"] is True
    assert report["source_status_summary"]["upstream_summary_matches"] is True
    assert report["source_status_summary"]["validation_commands_preserved"] is True
    assert report["source_status_summary"]["validation_command_count"] == 1
    assert report["source_status_summary"]["validation_only_commands"] == 1
    assert report["source_status_summary"]["check_count"] == 12
    assert report["source_status_summary"]["failed_checks"] == 0
    assert report["summary"]["pending_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert report["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert report["summary"]["validation_command_count"] == 1
    assert report["summary"]["validation_only_commands"] == 1
    assert report["summary"]["command_hash_mismatches"] == 0


def test_build_report_fails_when_validation_command_hash_drifts(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["handoff_files"][0]["validation_command_sha256"] = "0" * 64
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "benchmark_unblock_validation_command_hash_mismatch" in report["blockers"]
    assert report["summary"]["command_hash_mismatches"] == 1
    assert report["source_status_summary"]["validation_command_hashes_match"] is False


def test_build_report_fails_on_missing_markdown_content(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    Path(bundle["handoff_files"][0]["path"]).write_text("missing fields", encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "benchmark_unblock_handoff_content_mismatch" in report["blockers"]
    assert report["source_status_summary"]["handoff_markdown_matches_manifest"] is False
    assert report["source_status_summary"]["failed_checks"] == 1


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
    assert "benchmark_unblock_handoff_content_mismatch" in report["blockers"]
    assert "20260604T-ml-wave1-acceptance-checklist.json" in next(
        check["detail"] for check in report["checks"] if check["name"] == "handoff_markdown_matches_manifest"
    )


def test_build_report_fails_when_bundle_source_points_to_other_queue(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path, source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "benchmark_unblock_handoff_bundle_queue_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["bundle_source_matches_queue"] is False


def test_build_report_fails_when_category_rollups_drift(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["summary"]["artifact"] = 0
    bundle["summary"]["env"] = 1
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "benchmark_unblock_category_rollup_mismatch" in report["blockers"]
    assert report["source_status_summary"]["category_rollups_match"] is False


def test_build_report_fails_when_validation_command_counts_drift(tmp_path: Path, monkeypatch) -> None:
    queue_path, bundle_path = write_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["summary"]["validation_only_commands"] = 0
    bundle["source"]["source_status_summary"]["validation_only_commands"] = 0
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", queue_path=queue_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "benchmark_unblock_validation_command_mismatch" in report["blockers"]
    assert report["source_status_summary"]["validation_commands_preserved"] is False
