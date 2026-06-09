from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_parallel_handoff_consistency as consistency  # noqa: E402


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


def fingerprints(commands: list[str]) -> list[dict[str, object]]:
    return [
        {"index": index, "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest()}
        for index, command in enumerate(commands)
    ]


def write_bundle_inputs(tmp_path: Path, *, source_mismatch: bool = False) -> tuple[Path, Path]:
    dispatch_path = tmp_path / "20260604T-ml-parallel-work-packages.json"
    bundle_path = tmp_path / "20260604T-ml-parallel-handoff-bundle.json"
    handoff = tmp_path / "claim.md"
    handoff.write_text(
        "\n".join(
            [
                "# ml-ml_data_governed_acquisition",
                "ml_data_governed_acquisition",
                "ready_validation_only",
                "ml-data",
                "dataset",
                "Governed acquisition only.",
                "Use an external TAMANDUA_ML_DATA_ROOT outside the repository.",
                ".\\wave_1.ps1",
                ".\\wave_1.ps1 -Execute",
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "validate safe state",
                fingerprints(["validate safe state"])[0]["command_sha256"],
            ]
        ),
        encoding="utf-8",
    )
    dispatch = {
        "source": {
            "source_status_summary": {
                "blocked_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "blocked_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
        },
        "claims": [
            {
                "claim_id": "ml-ml_data_governed_acquisition",
                "package_id": "ml_data_governed_acquisition",
                "claim_status": "ready_validation_only",
                "evidence_status": "validation_only_not_evidence",
                "evidence_usable_for_goal": False,
                "owner_role": "ml-data",
                "parallel_group": "dataset",
                "claim_boundary": "Governed acquisition only.",
                "resolution_contract": ["Use an external TAMANDUA_ML_DATA_ROOT outside the repository."],
                "validation_command": ".\\wave_1.ps1",
                "execute_command": ".\\wave_1.ps1 -Execute",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "safe_commands": ["validate safe state"],
                "safe_command_fingerprints": fingerprints(["validate safe state"]),
            }
        ]
    }
    bundle = {
        "source": {
            "parallel_work_packages": str(tmp_path / "other-dispatch.json") if source_mismatch else str(dispatch_path),
            "source_work_packages_summary": {
                "blocked_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                **GOAL_SNAPSHOT,
            },
        },
        "summary": {
            "blocked_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
        },
        "claim_files": [
            {
                "claim_id": "ml-ml_data_governed_acquisition",
                "package_id": "ml_data_governed_acquisition",
                "claim_status": "ready_validation_only",
                "evidence_status": "validation_only_not_evidence",
                "evidence_usable_for_goal": False,
                "block_category": None,
                "path": str(handoff),
                "validation_command_present": True,
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "safe_command_fingerprints": fingerprints(["validate safe state"]),
            }
        ]
    }
    dispatch_path.write_text(json.dumps(dispatch), encoding="utf-8")
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    return dispatch_path, bundle_path


def test_build_report_passes_when_dispatch_and_handoff_match(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is True
    assert report["blockers"] == []
    assert report["summary"]["dispatch_claims"] == 1
    assert report["summary"]["source_mismatches"] == 0
    assert report["summary"]["orphan_handoff_files"] == 0
    source_summary = report["source_status_summary"]
    assert source_summary["dispatch_valid"] is True
    assert source_summary["handoff_bundle_valid"] is True
    assert source_summary["claim_ids_match"] is True
    assert source_summary["claim_evidence_usability_match"] is True
    assert source_summary["claim_safe_command_fingerprints_match"] is True
    assert source_summary["claim_block_category_match"] is True
    assert source_summary["no_orphan_handoff_files"] is True
    assert source_summary["blocked_category_rollups_match"] is True
    assert source_summary["claim_command_exposure_match"] is True
    assert source_summary["check_count"] == 13
    assert source_summary["failed_checks"] == 0
    assert source_summary["consistent"] is True
    assert report["summary"]["dispatch_validation_command_claims"] == 1
    assert report["summary"]["handoff_validation_command_claim_files"] == 1
    assert report["summary"]["dispatch_execute_guard_claims"] == 1
    assert report["summary"]["handoff_execute_guard_claim_files"] == 1
    assert report["summary"]["dispatch_evidence_usable_for_goal"] == 0
    assert report["summary"]["handoff_evidence_usable_for_goal"] == 0
    assert report["summary"]["blocked_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}


def test_build_report_fails_on_missing_handoff_content(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    Path(bundle["claim_files"][0]["path"]).write_text("missing fields", encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "handoff_content_mismatch" in report["blockers"]


def test_build_report_fails_on_orphan_handoff_file(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    (tmp_path / "ml-stale-claim.md").write_text("old claim", encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "orphan_parallel_handoff_files" in report["blockers"]
    assert report["summary"]["orphan_handoff_files"] == 1
    assert report["source_status_summary"]["no_orphan_handoff_files"] is False


def test_build_report_fails_on_missing_execute_or_safe_command_content(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    Path(bundle["claim_files"][0]["path"]).write_text(
        "\n".join(
            [
                "ml-ml_data_governed_acquisition",
                "ml_data_governed_acquisition",
                "ready_validation_only",
                "ml-data",
                "dataset",
                "Governed acquisition only.",
                ".\\wave_1.ps1",
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "handoff_content_mismatch" in report["blockers"]
    detail = next(check["detail"] for check in report["checks"] if check["name"] == "handoff_content_matches_claims")
    assert ".\\wave_1.ps1 -Execute" in detail
    assert "validate safe state" in detail


def test_build_report_fails_on_fingerprint_mismatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["claim_files"][0]["safe_command_fingerprints"][0]["command_sha256"] = "0" * 64
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "claim_safe_command_fingerprint_mismatch" in report["blockers"]
    assert report["source_status_summary"]["claim_safe_command_fingerprints_match"] is False
    assert report["summary"]["fingerprint_mismatches"] == 1


def test_build_report_fails_when_bundle_source_points_to_other_dispatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path, source_mismatch=True)
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert report["summary"]["source_mismatches"] == 1
    assert "parallel_handoff_bundle_dispatch_source_mismatch" in report["blockers"]
    assert report["source_status_summary"]["bundle_source_matches_dispatch"] is False


def test_build_report_fails_on_block_category_mismatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    dispatch = json.loads(dispatch_path.read_text(encoding="utf-8"))
    dispatch["claims"][0]["claim_status"] = "blocked_env"
    dispatch["claims"][0]["evidence_status"] = "blocked_env"
    dispatch["source"]["source_status_summary"]["blocked_by_category"] = {
        "dependency": 0,
        "artifact": 0,
        "env": 1,
        "other": 0,
    }
    dispatch["summary"]["blocked_by_category"] = {"dependency": 0, "artifact": 0, "env": 1, "other": 0}
    dispatch_path.write_text(json.dumps(dispatch), encoding="utf-8")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["claim_files"][0]["claim_status"] = "blocked_env"
    bundle["claim_files"][0]["evidence_status"] = "blocked_env"
    bundle["claim_files"][0]["block_category"] = "artifact"
    bundle["summary"]["blocked_by_category"] = {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    bundle["source"]["source_work_packages_summary"]["blocked_by_category"] = {
        "dependency": 0,
        "artifact": 1,
        "env": 0,
        "other": 0,
    }
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "claim_block_category_mismatch" in report["blockers"]
    assert "blocked_category_rollup_mismatch" in report["blockers"]


def test_build_report_fails_on_command_exposure_mismatch(tmp_path: Path, monkeypatch) -> None:
    dispatch_path, bundle_path = write_bundle_inputs(tmp_path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["claim_files"][0]["validation_command_present"] = False
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(report_id="test", dispatch_path=dispatch_path, bundle_path=bundle_path)

    assert report["consistent"] is False
    assert "claim_command_exposure_mismatch" in report["blockers"]
    assert report["source_status_summary"]["claim_command_exposure_match"] is False
