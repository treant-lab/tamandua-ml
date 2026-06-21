import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_lane_rollup as rollup  # noqa: E402


GOAL_SUMMARY = {
    "goal_complete": False,
    "completion_state": "partial_evidence",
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
    "evidence_status_summary": {"missing_required_evidence": 12},
    "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
}


def modality(lane_id: str) -> dict[str, object]:
    return {
        "ML-0": {
            "mode": "pipeline_smoke",
            "execution_surface": "planning_smoke",
            "detection_target": "none",
            "integration_level": "contract_only",
            "requires_candidate_model": False,
            "requires_agent_onnx": False,
            "requires_tamandua_integration": False,
        },
        "ML-1": {
            "mode": "standalone_model_detection",
            "execution_surface": "python_model",
            "detection_target": "model_verdict",
            "integration_level": "standalone",
            "requires_candidate_model": True,
            "requires_agent_onnx": False,
            "requires_tamandua_integration": False,
        },
    }[lane_id]


def test_lane_pending_counts_groups_unknown_as_other() -> None:
    counts = rollup.lane_pending_counts([
        {"category": "dependency"},
        {"category": "artifact"},
        {"category": "env"},
        {"category": "manual"},
    ])

    assert counts == {"dependency": 1, "artifact": 1, "env": 1, "other": 1}


def test_build_report_rolls_up_pending_items(monkeypatch, tmp_path: Path) -> None:
    matrix_path = tmp_path / "matrix.json"
    status_path = tmp_path / "status.json"
    consistency_path = tmp_path / "consistency.json"
    matrix_path.write_text(
        __import__("json").dumps(
            {
                "lanes": [
                    {
                        "lane_id": "ML-0",
                        "title": "Smoke",
                        "scope": "pipeline_smoke",
                        "benchmark_modality": modality("ML-0"),
                        "parallel_group": "contract-smoke",
                        "current_status": "evidence_exists",
                        "guarded_commands": {"execute_guard_env": None},
                        "claim_boundary": "smoke only",
                    },
                    {
                        "lane_id": "ML-1",
                        "title": "Model",
                        "scope": "isolated_model",
                        "benchmark_modality": modality("ML-1"),
                        "parallel_group": "model-quality",
                        "current_status": "blocked_artifact",
                        "guarded_commands": {"execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING"},
                        "claim_boundary": "model quality only",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    status_path.write_text(
        __import__("json").dumps(
            {
                "source": {
                    "benchmark_unblock_queue": str(tmp_path / "queue.json"),
                    "benchmark_unblock_handoff_consistency": str(consistency_path),
                    "source_status_summary": GOAL_SUMMARY,
                },
                "summary": {
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "contract_packets_validated": 0,
                    "contract_packets_all_validated": True,
                    "next_operator_publication_decision": "hold_do_not_push",
                    "ml2_ml3_agent_smoke_unblocks_production": False,
                    "pending_by_category": {"dependency": 0, "artifact": 1, "env": 0, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                },
                "items": [
                    {
                        "lane_id": "ML-1",
                        "unblock_id": "ml-benchmark-unblock-001",
                        "category": "artifact",
                        "priority": 1,
                        "resolved": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    consistency_path.write_text(
        __import__("json").dumps(
            {
                "configuration": {
                    "benchmark_unblock_queue": str(tmp_path / "queue.json"),
                    "benchmark_unblock_validation_status": str(status_path),
                    "benchmark_unblock_handoff_consistency": str(consistency_path),
                },
                "summary": {
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "contract_packets_validated": 0,
                    "contract_packets_all_validated": True,
                    "next_operator_publication_decision": "hold_do_not_push",
                    "ml2_ml3_agent_smoke_unblocks_production": False,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(rollup, "validate_contract", lambda *args: "jsonschema+built-in")

    report = rollup.build_report(
        report_id="test",
        matrix_path=matrix_path,
        status_path=status_path,
        status_consistency_path=consistency_path,
    )

    assert report["summary"]["total_pending_items"] == 1
    assert report["summary"]["pending_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert report["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5
    assert report["summary"]["standalone_detection_lanes"] == 1
    assert report["summary"]["agent_onnx_detection_lanes"] == 0
    assert report["summary"]["tamandua_detection_lanes"] == 0
    assert report["summary"]["standalone_detection_surface_covered"] is True
    assert report["summary"]["agent_onnx_detection_surface_covered"] is False
    assert report["summary"]["tamandua_detection_surface_covered"] is False
    assert report["summary"]["benchmark_detection_surface_contract_ready"] is False
    assert report["lanes"][0]["ready_for_benchmark"] is True
    assert report["lanes"][1]["pending_by_category"]["artifact"] == 1
    assert report["lanes"][1]["benchmark_modality"]["mode"] == "standalone_model_detection"
    assert report["source"]["source_alignment"]["status_source_matches_handoff_consistency"] is True
    source_summary = report["source"]["source_status_summary"]
    assert source_summary["matrix_validated"] is True
    assert source_summary["status_validated"] is True
    assert source_summary["status_consistency_validated"] is True
    assert source_summary["source_alignment_verified"] is True
    assert source_summary["rollup_pending_items"] == 1
    assert source_summary["pending_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert source_summary["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["standalone_detection_lane_ids"] == ["ML-1"]
    assert source_summary["agent_onnx_detection_lane_ids"] == []
    assert source_summary["tamandua_detection_lane_ids"] == []
    assert source_summary["standalone_detection_surface_covered"] is True
    assert source_summary["agent_onnx_detection_surface_covered"] is False
    assert source_summary["tamandua_detection_surface_covered"] is False
    assert source_summary["benchmark_detection_surface_contract_ready"] is False
    assert source_summary["pending_item_ids"] == ["ml-benchmark-unblock-001"]
    assert source_summary["ready_lane_ids"] == ["ML-0"]


def test_build_report_rejects_crossed_status_consistency_source(monkeypatch, tmp_path: Path) -> None:
    matrix_path = tmp_path / "matrix.json"
    status_path = tmp_path / "status.json"
    consistency_path = tmp_path / "consistency.json"
    matrix_path.write_text(
        __import__("json").dumps(
            {
                "lanes": [
                    {
                        "lane_id": "ML-0",
                        "title": "Smoke",
                        "scope": "pipeline_smoke",
                        "benchmark_modality": modality("ML-0"),
                        "parallel_group": "contract-smoke",
                        "current_status": "evidence_exists",
                        "guarded_commands": {"execute_guard_env": None},
                        "claim_boundary": "smoke only",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    status_path.write_text(
        __import__("json").dumps(
            {
                "source": {
                    "benchmark_unblock_queue": str(tmp_path / "queue.json"),
                    "benchmark_unblock_handoff_consistency": str(tmp_path / "other-consistency.json"),
                    "source_status_summary": GOAL_SUMMARY,
                },
                "summary": {
                    "upstream_ready_validation_only": 0,
                    "upstream_blocked": 0,
                    "pending_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                },
                "items": [],
            }
        ),
        encoding="utf-8",
    )
    consistency_path.write_text(
        __import__("json").dumps(
            {
                "configuration": {
                    "benchmark_unblock_queue": str(tmp_path / "queue.json"),
                    "benchmark_unblock_validation_status": str(status_path),
                    "benchmark_unblock_handoff_consistency": str(consistency_path),
                },
                "summary": {"upstream_ready_validation_only": 0, "upstream_blocked": 0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(rollup, "validate_contract", lambda *args: "jsonschema+built-in")

    try:
        rollup.build_report(
            report_id="test",
            matrix_path=matrix_path,
            status_path=status_path,
            status_consistency_path=consistency_path,
        )
    except ValueError as exc:
        assert "source alignment failed" in str(exc)
    else:
        raise AssertionError("expected crossed status consistency source to fail")
