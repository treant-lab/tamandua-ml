from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_handoff_consistency as consistency  # noqa: E402


GOAL_SNAPSHOT = {
    "goal_complete": False,
    "completion_state": "partial_evidence",
    "goal_missing_requirements": 1,
    "goal_required_evidence_total": 2,
    "goal_present_required_evidence": 1,
    "goal_usable_required_evidence": 1,
    "goal_missing_required_evidence": 1,
    "goal_unusable_present_required_evidence": 0,
    "next_unproven_requirement_id": "ml1_candidate_quality",
    "next_unproven_requirement_phase": "02-ml1-candidate-quality",
    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
    "missing_requirement_ids": ["ml1_candidate_quality"],
    "evidence_status_summary": {
        "total_required_evidence": 2,
        "present_required_evidence": 1,
        "usable_required_evidence": 1,
        "missing_required_evidence": 1,
        "unusable_present_required_evidence": 0,
        "by_status": {"usable": 1, "missing": 1},
    },
    "next_unproven_requirement": {
        "id": "ml1_candidate_quality",
        "phase": "02-ml1-candidate-quality",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
    },
}


def write_bundle_inputs(tmp_path: Path, *, source_mismatch: bool = False) -> tuple[Path, Path]:
    matrix_path = tmp_path / "20260604T-ml-benchmark-execution-matrix.json"
    bundle_path = tmp_path / "20260604T-ml-benchmark-handoff-bundle.json"
    handoff = tmp_path / "ml-1.md"
    validation_hash = hashlib.sha256("& 'wave_2_ml1_candidate_launcher.ps1'".encode("utf-8")).hexdigest()
    handoff.write_text(
        "\n".join(
            [
                "# ML-1: Isolated model quality",
                "blocked_artifact",
                "isolated_model",
                "model-quality",
                "Standalone only.",
                "Quality gate pass.",
                "& 'wave_2_ml1_candidate_launcher.ps1'",
                "TAMANDUA_ALLOW_ML_TRAINING",
                validation_hash,
            ]
        ),
        encoding="utf-8",
    )
    matrix = {
        "source": {
            "source_status_summary": {
                "evidence_exists_lanes": 0,
                "ready_validation_only_lanes": 0,
                "blocked_lanes": 1,
                **GOAL_SNAPSHOT,
            },
            "source_parallel_work_summary": {
                "parallel_claims": 3,
                "ready_validation_only_claims": 1,
                "blocked_claims": 1,
                "evidence_exists_claims": 1,
                "ready_validation_only_claim_ids": ["ml-ml_data_governed_acquisition"],
                "blocked_claim_ids": ["ml-ml1_train_candidate_and_model_card"],
                "evidence_exists_claim_ids": ["ml-ml0_contracts_and_smoke_refresh"],
            },
        },
        "summary": {
            "evidence_exists": 0,
            "ready_validation_only": 0,
            "blocked": 1,
        },
        "lanes": [
            {
                "lane_id": "ML-1",
                "title": "Isolated model quality",
                "scope": "isolated_model",
                "parallel_group": "model-quality",
                "current_status": "blocked_artifact",
                "evidence_status": "blocked_artifact",
                "evidence_usable_for_goal": False,
                "claim_boundary": "Standalone only.",
                "promotion_gate": "Quality gate pass.",
                "guarded_commands": {
                    "validation_command": "& 'wave_2_ml1_candidate_launcher.ps1'",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
                },
            }
        ]
    }
    bundle = {
        "source": {
            "benchmark_execution_matrix": str(tmp_path / "other-matrix.json") if source_mismatch else str(matrix_path),
            "source_parallel_work_summary": {
                "parallel_claims": 3,
                "ready_validation_only_claims": 1,
                "blocked_claims": 1,
                "evidence_exists_claims": 1,
                "ready_validation_only_claim_ids": ["ml-ml_data_governed_acquisition"],
                "blocked_claim_ids": ["ml-ml1_train_candidate_and_model_card"],
                "evidence_exists_claim_ids": ["ml-ml0_contracts_and_smoke_refresh"],
            },
            "source_status_summary": {
                "evidence_exists": 0,
                "ready_validation_only": 0,
                "blocked": 1,
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "evidence_exists": 0,
            "ready_validation_only": 0,
            "blocked": 1,
        },
        "lane_files": [
            {
                "lane_id": "ML-1",
                "scope": "isolated_model",
                "current_status": "blocked_artifact",
                "evidence_status": "blocked_artifact",
                "evidence_usable_for_goal": False,
                "path": str(handoff),
                "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
                "guarded_command_fingerprints": [
                    {"name": "validation_command", "command_sha256": validation_hash}
                ],
            }
        ]
    }
    matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    return matrix_path, bundle_path


def test_build_report_passes_when_matrix_and_handoff_match(tmp_path: Path, monkeypatch) -> None:
    matrix_path, bundle_path = write_bundle_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", matrix_path=matrix_path, bundle_path=bundle_path)

    assert report["consistent"] is True
    assert report["blockers"] == []
    assert report["summary"]["matrix_lanes"] == 1
    assert report["summary"]["source_mismatches"] == 0
    assert report["summary"]["orphan_handoff_files"] == 0
    assert report["summary"]["fingerprint_mismatches"] == 0
    assert report["source_status_summary"]["matrix_validated"] is True
    assert report["source_status_summary"]["bundle_validated"] is True
    assert report["source_status_summary"]["lane_evidence_usability_match"] is True
    assert report["source_status_summary"]["lane_guarded_command_fingerprints_match"] is True
    assert report["source_status_summary"]["no_orphan_handoff_files"] is True
    assert report["source_status_summary"]["status_rollups_match"] is True
    assert report["source_status_summary"]["upstream_parallel_summary_matches"] is True
    assert report["source_status_summary"]["check_count"] == 12
    assert report["source_status_summary"]["failed_checks"] == 0
    assert report["summary"]["blocked"] == 1
    assert report["summary"]["evidence_exists"] == 0
    assert report["summary"]["matrix_evidence_usable_for_goal"] == 0
    assert report["summary"]["handoff_evidence_usable_for_goal"] == 0
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 1


def test_build_report_fails_on_missing_handoff_content(tmp_path: Path, monkeypatch) -> None:
    matrix_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    Path(bundle["lane_files"][0]["path"]).write_text("missing fields", encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", matrix_path=matrix_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "handoff_content_mismatch" in report["blockers"]
    assert report["source_status_summary"]["handoff_content_matches_lanes"] is False
    assert report["source_status_summary"]["failed_checks"] == 1


def test_build_report_fails_on_orphan_handoff_file(tmp_path: Path, monkeypatch) -> None:
    matrix_path, bundle_path = write_bundle_inputs(tmp_path)
    (tmp_path / "ml-9-stale-lane.md").write_text("old lane", encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", matrix_path=matrix_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "orphan_benchmark_handoff_files" in report["blockers"]
    assert report["summary"]["orphan_handoff_files"] == 1
    assert report["source_status_summary"]["no_orphan_handoff_files"] is False


def test_build_report_fails_when_fingerprints_drift(tmp_path: Path, monkeypatch) -> None:
    matrix_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["lane_files"][0]["guarded_command_fingerprints"][0]["command_sha256"] = "0" * 64
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", matrix_path=matrix_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "lane_guarded_command_fingerprint_mismatch" in report["blockers"]
    assert report["summary"]["fingerprint_mismatches"] == 1
    assert report["source_status_summary"]["lane_guarded_command_fingerprints_match"] is False


def test_build_report_fails_when_bundle_source_points_to_other_matrix(tmp_path: Path, monkeypatch) -> None:
    matrix_path, bundle_path = write_bundle_inputs(tmp_path, source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", matrix_path=matrix_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "benchmark_handoff_bundle_matrix_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["bundle_source_matches_matrix"] is False


def test_build_report_fails_when_status_rollups_drift(tmp_path: Path, monkeypatch) -> None:
    matrix_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["summary"]["blocked"] = 0
    bundle["summary"]["evidence_exists"] = 1
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", matrix_path=matrix_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "benchmark_status_rollup_mismatch" in report["blockers"]
    assert report["source_status_summary"]["status_rollups_match"] is False
