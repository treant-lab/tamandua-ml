from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_mirror_publication_audit import build_report, render_markdown  # noqa: E402


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, text=True, capture_output=True)


def init_repo(path: Path, *, dirty: bool = False) -> None:
    path.mkdir(parents=True)
    git(path, "init", "-b", "main")
    (path / "README.md").write_text("# mirror\n", encoding="utf-8")
    git(path, "add", "README.md")
    git(path, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "initial")
    if dirty:
        (path / "docs").mkdir()
        (path / "docs" / "benchmarks").mkdir()
        (path / "docs" / "benchmarks" / "README.md").write_text("pending\n", encoding="utf-8")


def write_manifest(
    tmp_path: Path,
    *,
    ml_build: str | None = None,
    initial_publication_decision: dict | None = None,
    experimental_release_gate: dict | None = None,
) -> Path:
    artifact_policy = {
        "status": "resolved",
        "source_mirror_policy": "metadata_and_code_only",
        "release_artifact_policy": "release artifacts require benchmark gates",
    }
    manifest = {
        "staging_root": "staging",
        "components": [
            {
                "name": "tamandua-agent",
                "wave": 1,
                "sources": [],
                "build": None,
            },
            {
                "name": "tamandua-ml",
                "wave": 5,
                "sources": [],
                "build": ml_build,
                "build_note": "Experimental",
                "artifact_policy": artifact_policy,
                "initial_publication_decision": initial_publication_decision or {},
                "experimental_release_gate": experimental_release_gate or {},
                "hold": True,
                "hold_reason": "Experimental release gate",
            },
        ],
    }
    path = tmp_path / "mirror_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def write_platform_readiness_audit(tmp_path: Path, *, ready: bool, completion_state: str) -> Path:
    path = tmp_path / "ml-platform-readiness.json"
    path.write_text(
        json.dumps(
            {
                "production_candidate_ready": ready,
                "completion_summary": {
                    "completion_state": completion_state,
                    "proven": 10 if ready else 1,
                    "total_requirements": 10,
                    "goal_missing_requirements": 0 if ready else 9,
                    "missing_requirement_ids": [] if ready else ["wave1_governed_acquisition", "ml1_model_quality"],
                    "next_unproven_requirement_id": "none" if ready else "wave1_governed_acquisition",
                    "next_unproven_requirement_phase": "complete" if ready else "01-wave1-manifest-publication",
                    "next_unproven_execute_guard_env": "none" if ready else "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                },
                "completion_requirements": [
                    {
                        "requirement_id": "wave1_governed_acquisition",
                        "lane": "Wave 1",
                        "title": "Governed acquisition",
                        "status": "proven" if ready else "incomplete",
                    },
                    {
                        "requirement_id": "ml1_model_quality",
                        "lane": "ML-1",
                        "title": "Standalone model benchmark",
                        "status": "proven" if ready else "missing",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_build_report_keeps_tamandua_ml_on_hold_when_dirty(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    staging = tmp_path / "staging"
    init_repo(staging / "tamandua-agent")
    init_repo(staging / "tamandua-ml", dirty=True)

    report = build_report(report_id="test", manifest_path=manifest)

    assert report["summary"]["tamandua_ml_present"] is True
    assert report["summary"]["tamandua_ml_hold"] is True
    assert report["summary"]["tamandua_ml_dirty_count"] == 1
    assert report["summary"]["tamandua_ml_publication_ready"] is False
    assert report["summary"]["tamandua_ml_publication_decision"] == "hold_do_not_push"
    assert "manifest_hold_active" in report["summary"]["tamandua_ml_publication_blockers"]
    assert "ml_experimental_release_gate_active" in report["summary"]["tamandua_ml_publication_blockers"]
    assert "ml_staging_dirty" in report["summary"]["tamandua_ml_publication_blockers"]
    assert "ml_artifact_policy_unresolved" not in report["summary"]["tamandua_ml_publication_blockers"]
    assert report["summary"]["recommended_next_action"] == (
        "keep_tamandua_ml_mirror_on_hold_until_experimental_release_gate_clears"
    )
    ml = next(component for component in report["components"] if component["name"] == "tamandua-ml")
    assert ml["dirty_top_levels"] == ["docs"]
    assert ml["publication_blockers"] == report["summary"]["tamandua_ml_publication_blockers"]
    criteria = {item["id"]: item for item in report["summary"]["tamandua_ml_clearance_criteria"]}
    assert criteria["ml_manifest_hold_removed"]["passed"] is False
    assert criteria["ml_experimental_release_gate_cleared"]["passed"] is False
    assert criteria["ml_staging_clean"]["passed"] is False
    assert criteria["ml_artifact_policy_resolved"]["passed"] is True


def test_build_report_treats_ml_build_as_standalone_validation_defined(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, ml_build="python -m pytest tests/test_smoke.py -q")
    staging = tmp_path / "staging"
    init_repo(staging / "tamandua-agent")
    init_repo(staging / "tamandua-ml")

    report = build_report(report_id="test", manifest_path=manifest)

    blockers = report["summary"]["tamandua_ml_publication_blockers"]
    assert "ml_standalone_validation_deferred" not in blockers
    criteria = {item["id"]: item for item in report["summary"]["tamandua_ml_clearance_criteria"]}
    assert criteria["ml_standalone_validation_defined"]["passed"] is True
    assert criteria["ml_standalone_validation_defined"]["evidence"] == "Experimental"


def test_build_report_accepts_deferred_initial_ml_publication_decision(tmp_path: Path) -> None:
    decision = {
        "status": "deferred",
        "reason": "wait for model-card and benchmark gates",
    }
    manifest = write_manifest(tmp_path, initial_publication_decision=decision)
    staging = tmp_path / "staging"
    init_repo(staging / "tamandua-agent")
    init_repo(staging / "tamandua-ml")

    report = build_report(report_id="test", manifest_path=manifest)

    blockers = report["summary"]["tamandua_ml_publication_blockers"]
    assert "ml_remote_empty_initial_publish_requires_explicit_release_decision" not in blockers
    criteria = {item["id"]: item for item in report["summary"]["tamandua_ml_clearance_criteria"]}
    assert criteria["ml_initial_publication_decision_recorded"]["passed"] is True
    assert json.loads(criteria["ml_initial_publication_decision_recorded"]["evidence"]) == decision


def test_build_report_records_experimental_release_gate_evidence(tmp_path: Path) -> None:
    readiness = write_platform_readiness_audit(tmp_path, ready=False, completion_state="partial_evidence")
    gate = {
        "status": "active",
        "latest_platform_readiness_audit": str(readiness),
        "required_completion_state": "complete",
    }
    manifest = write_manifest(tmp_path, experimental_release_gate=gate)
    staging = tmp_path / "staging"
    init_repo(staging / "tamandua-agent")
    init_repo(staging / "tamandua-ml")

    report = build_report(report_id="test", manifest_path=manifest)

    blockers = report["summary"]["tamandua_ml_publication_blockers"]
    assert "ml_experimental_release_gate_active" in blockers
    criteria = {item["id"]: item for item in report["summary"]["tamandua_ml_clearance_criteria"]}
    criterion_evidence = json.loads(criteria["ml_experimental_release_gate_cleared"]["evidence"])
    gate_evidence = report["summary"]["tamandua_ml_experimental_release_gate_evidence"]
    assert criteria["ml_experimental_release_gate_cleared"]["passed"] is False
    assert "completion_requirements" not in criterion_evidence
    assert gate_evidence["readiness_audit_exists"] is True
    assert gate_evidence["production_candidate_ready"] is False
    assert gate_evidence["completion_state"] == "partial_evidence"
    assert gate_evidence["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert gate_evidence["next_unproven_requirement_phase"] == "01-wave1-manifest-publication"
    assert gate_evidence["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert gate_evidence["missing_requirement_ids"] == ["wave1_governed_acquisition", "ml1_model_quality"]
    assert gate_evidence["completion_requirements"] == [
        {
            "requirement_id": "wave1_governed_acquisition",
            "lane": "Wave 1",
            "status": "incomplete",
            "title": "Governed acquisition",
        },
        {
            "requirement_id": "ml1_model_quality",
            "lane": "ML-1",
            "status": "missing",
            "title": "Standalone model benchmark",
        },
    ]


def test_render_markdown_exposes_decision(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    staging = tmp_path / "staging"
    init_repo(staging / "tamandua-agent")
    init_repo(staging / "tamandua-ml", dirty=True)

    markdown = render_markdown(build_report(report_id="test", manifest_path=manifest))

    assert "Tamandua ML publication ready: `False`" in markdown
    assert "Tamandua ML decision: `hold_do_not_push`" in markdown
    assert "## Tamandua ML Publication Blockers" in markdown
    assert "`ml_experimental_release_gate_active`" in markdown
    assert "## Tamandua ML Clearance Criteria" in markdown
    assert "## Tamandua ML Experimental Gate Evidence" in markdown
    assert "### Platform Requirements" in markdown
    assert "| tamandua-ml | `True` | `1` |" in markdown
