from __future__ import annotations

import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_handoff_bundle as bundle  # noqa: E402


def test_build_bundle_writes_readme_and_lane_files(tmp_path: Path, monkeypatch) -> None:
    matrix_path = tmp_path / "20260604T-ml-benchmark-execution-matrix.json"
    matrix_path.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "handoff"
    matrix = {
        "source": {
            "source_status_summary": {
                "goal_complete": False,
                "completion_state": "partial_evidence",
                "goal_snapshot_anchor_check_passed": True,
                "goal_missing_requirements": 9,
                "goal_required_evidence_total": 16,
                "goal_present_required_evidence": 4,
                "goal_usable_required_evidence": 1,
                "goal_missing_required_evidence": 12,
                "goal_unusable_present_required_evidence": 3,
                "next_unproven_requirement_id": "wave1_governed_acquisition",
                "next_unproven_requirement_phase": "01-wave1-manifest-publication",
                "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "missing_requirement_ids": ["wave1_governed_acquisition"],
                "evidence_status_summary": {"usable": 1},
                "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
            },
            "source_parallel_work_summary": {
                "parallel_claims": 3,
                "ready_validation_only_claims": 1,
                "blocked_claims": 1,
                "evidence_exists_claims": 1,
                "ready_validation_only_claim_ids": ["ml-ml_data_governed_acquisition"],
                "blocked_claim_ids": ["ml-ml1_train_candidate_and_model_card"],
                "evidence_exists_claim_ids": ["ml-ml0_contracts_and_smoke_refresh"],
            }
        },
        "lanes": [
            {
                "lane_id": "ML-0",
                "title": "Pipeline smoke",
                "scope": "pipeline_smoke",
                "parallel_group": "contract-smoke",
                "current_status": "evidence_exists",
                "evidence_status": "smoke_artifact",
                "evidence_usable_for_goal": False,
                "dependencies": [],
                "required_evidence": ["Smoke report"],
                "current_evidence": [
                    {
                        "name": "smoke",
                        "path": "smoke.json",
                        "exists": True,
                        "evidence_status": "smoke_artifact",
                        "evidence_usable_for_goal": False,
                        "claim": "Smoke only",
                    }
                ],
                "guarded_commands": {"validation_command": None, "execute_command": None, "execute_guard_env": None},
                "blockers": [],
                "promotion_gate": "No promotion.",
                "claim_boundary": "Smoke only.",
            },
            {
                "lane_id": "ML-1",
                "title": "Isolated model quality",
                "scope": "isolated_model",
                "parallel_group": "model-quality",
                "current_status": "blocked_artifact",
                "evidence_status": "blocked_artifact",
                "evidence_usable_for_goal": False,
                "dependencies": ["Wave-1"],
                "required_evidence": ["Manifest"],
                "current_evidence": [
                    {
                        "name": "manifest",
                        "path": "manifest.json",
                        "exists": False,
                        "evidence_status": "missing",
                        "evidence_usable_for_goal": False,
                        "claim": "Required",
                    }
                ],
                "guarded_commands": {
                    "validation_command": "& 'wave_2_ml1_candidate_launcher.ps1'",
                    "execute_command": "& 'wave_2_ml1_candidate_launcher.ps1' -Execute",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
                },
                "blockers": ["missing_canonical_dataset_manifest"],
                "promotion_gate": "Quality gate pass.",
                "claim_boundary": "Standalone only.",
            },
        ]
    }

    monkeypatch.setattr(bundle, "validate_contract", lambda *args: "jsonschema+built-in")
    monkeypatch.setattr(bundle, "load_json", lambda path: matrix)
    output_dir.mkdir()
    stale_handoff = output_dir / "ml-9-stale-lane.md"
    stale_handoff.write_text("old lane", encoding="utf-8")

    manifest = bundle.build_bundle(report_id="test", matrix_path=matrix_path, output_dir=output_dir)

    assert not stale_handoff.exists()
    assert manifest["summary"]["total_lane_files"] == 2
    assert manifest["summary"]["evidence_exists"] == 1
    assert manifest["summary"]["blocked"] == 1
    assert manifest["summary"]["evidence_usable_for_goal"] == 0
    assert manifest["source"]["source_status_summary"]["source_matrix_lanes"] == 2
    assert manifest["source"]["source_status_summary"]["lane_files_written"] == 2
    assert manifest["source"]["source_status_summary"]["validation_command_lanes"] == 1
    assert manifest["source"]["source_status_summary"]["execute_guard_lanes"] == 1
    assert manifest["source"]["source_status_summary"]["evidence_usable_for_goal"] == 0
    assert manifest["source"]["source_parallel_work_summary"]["ready_validation_only_claim_ids"] == [
        "ml-ml_data_governed_acquisition"
    ]
    lane = next(item for item in manifest["lane_files"] if item["lane_id"] == "ML-1")
    assert lane["guarded_command_fingerprints"] == [
        {
            "name": "validation_command",
            "command_sha256": hashlib.sha256("& 'wave_2_ml1_candidate_launcher.ps1'".encode("utf-8")).hexdigest(),
        },
        {
            "name": "execute_command",
            "command_sha256": hashlib.sha256(
                "& 'wave_2_ml1_candidate_launcher.ps1' -Execute".encode("utf-8")
            ).hexdigest(),
        },
    ]
    lane_content = (output_dir / "ml-1-isolated-model-quality.md").read_text(encoding="utf-8")
    assert lane["guarded_command_fingerprints"][0]["command_sha256"] in lane_content
    assert lane["guarded_command_fingerprints"][1]["command_sha256"] in lane_content
    assert manifest["summary"]["upstream_ready_validation_only"] == 1
    assert manifest["summary"]["upstream_blocked"] == 1
    assert (output_dir / "README.md").exists()
    assert "ml-ml_data_governed_acquisition" in (output_dir / "README.md").read_text(encoding="utf-8")
    assert all(Path(item["path"]).exists() or (ROOT / item["path"]).exists() for item in manifest["lane_files"])
