import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_critical_path as critical_path  # noqa: E402


GOAL_SNAPSHOT = {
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
    "evidence_status_summary": {
        "total_required_evidence": 16,
        "present_required_evidence": 4,
        "usable_required_evidence": 1,
        "missing_required_evidence": 12,
        "unusable_present_required_evidence": 3,
        "by_status": {"blocked_artifact": 3, "missing": 12, "usable": 1},
    },
    "next_unproven_requirement": {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": ["manifest_publish_receipt_incomplete"],
        "required_evidence": ["wave1-transcript.json"],
        "missing_or_unusable_evidence": ["wave1-transcript.json"],
    },
}


def write_rollup(path: Path, status_path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "summary": {
                    "total_pending_items": 2,
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "contract_packets_validated": 0,
                    "contract_packets_all_validated": True,
                    "next_operator_publication_decision": "hold_do_not_push",
                    "ml2_ml3_agent_smoke_unblocks_production": False,
                    "pending_by_category": {"dependency": 1, "artifact": 1, "env": 0, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                },
                "source": {
                    "benchmark_unblock_validation_status": str(status_path),
                    "source_alignment": {
                        "status_source_matches_handoff_consistency": True,
                        "consistency_configuration_matches_status": True,
                        "consistency_configuration_matches_queue": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )


def test_phase_for_env_uses_blocker_name() -> None:
    phase, reason = critical_path.phase_for({
        "target": "TAMANDUA_ML_API_KEY",
        "blocker": "missing_env:TAMANDUA_ML_API_KEY",
    })

    assert phase == "04-service-benchmark"
    assert "API auth" in reason


def test_phase_for_rustc_toolchain_blocker_is_onnx_parity() -> None:
    phase, reason = critical_path.phase_for({
        "target": "rustc_below_minimum_for_agent_onnx_parity",
        "blocker": "rustc_below_minimum_for_agent_onnx_parity",
    })

    assert phase == "03-onnx-agent-parity"
    assert "rustc 1.88.0" in reason
    assert "ort/libloading" in reason


def test_phase_for_candidate_onnx_metadata_is_onnx_parity() -> None:
    phase, reason = critical_path.phase_for({
        "target": "missing_candidate_onnx_metadata",
        "blocker": "missing_candidate_onnx_metadata",
    })

    assert phase == "03-onnx-agent-parity"
    assert "metadata sidecar" in reason
    assert "generated model contract" in reason


def test_phase_for_ml1_contract_and_card_artifacts_is_ml1_quality() -> None:
    for target in ("missing_ml1_model_contract", "missing_ml1_model_card"):
        phase, reason = critical_path.phase_for({"target": target, "blocker": target})

        assert phase == "02-ml1-candidate-quality"
        assert "ML-1" in reason


def test_build_report_groups_targets_and_orders_by_phase(monkeypatch, tmp_path: Path) -> None:
    rollup_path = tmp_path / "rollup.json"
    status_path = tmp_path / "status.json"
    write_rollup(rollup_path, status_path)
    status_path.write_text(
        json.dumps(
            {
                "summary": {
                    "pending": 2,
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "contract_packets_validated": 0,
                    "contract_packets_all_validated": True,
                    "next_operator_publication_decision": "hold_do_not_push",
                    "ml2_ml3_agent_smoke_unblocks_production": False,
                    "pending_by_category": {"dependency": 1, "artifact": 1, "env": 0, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                },
                "source": {"source_status_summary": GOAL_SNAPSHOT},
                "items": [
                    {
                        "unblock_id": "ml-benchmark-unblock-010",
                        "lane_id": "ML-2",
                        "category": "artifact",
                        "target": "missing_ml1_benchmark_report",
                        "blocker": "missing_ml1_benchmark_report",
                        "priority": 10,
                        "resolved": False,
                        "evidence_paths": ["docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json"],
                    },
                    {
                        "unblock_id": "ml-benchmark-unblock-001",
                        "lane_id": "ML-1",
                        "category": "dependency",
                        "target": "manifest_publish_receipt_incomplete",
                        "blocker": "manifest_publish_receipt_incomplete",
                        "priority": 1,
                        "resolved": False,
                        "evidence_paths": ["docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(critical_path, "validate_contract", lambda *args: "jsonschema+built-in")

    report = critical_path.build_report(report_id="test", rollup_path=rollup_path, status_path=status_path)

    assert report["summary"]["total_steps"] == 2
    assert report["source"]["source_alignment"] == {
        "critical_path_status_matches_rollup_status": True,
        "rollup_source_alignment_verified": True,
    }
    source_summary = report["source"]["source_status_summary"]
    assert source_summary["rollup_validated"] is True
    assert source_summary["status_validated"] is True
    assert source_summary["source_alignment_verified"] is True
    assert source_summary["pending_items"] == 2
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["pending_by_category"] == {"dependency": 1, "artifact": 1, "env": 0, "other": 0}
    assert source_summary["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert source_summary["pending_items_covered"] == 2
    assert source_summary["critical_path_steps"] == 2
    assert source_summary["phase_ids"] == ["01-wave1-manifest-publication", "02-ml1-candidate-quality"]
    assert report["critical_path"][0]["target"] == "manifest_publish_receipt_incomplete"
    assert "docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-pre-execution-checklist.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-operator-go-no-go-summary.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json" in report["critical_path"][0]["evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json" in report["critical_path"][0]["evidence_paths"]
    assert report["critical_path"][1]["target"] == "missing_ml1_benchmark_report"
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 5


def test_evidence_for_canonical_manifest_includes_full_wave1_chain() -> None:
    evidence = critical_path.evidence_for_target("missing_canonical_dataset_manifest", [])

    assert evidence == [
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-operator-go-no-go-summary.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-pre-execution-checklist.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ]


def test_build_report_orders_ml1_readiness_before_ml1_report(monkeypatch, tmp_path: Path) -> None:
    rollup_path = tmp_path / "rollup.json"
    status_path = tmp_path / "status.json"
    write_rollup(rollup_path, status_path)
    status_path.write_text(
        json.dumps(
            {
                "summary": {
                    "pending": 2,
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                    "contract_packets_validated": 0,
                    "contract_packets_all_validated": True,
                    "next_operator_publication_decision": "hold_do_not_push",
                    "ml2_ml3_agent_smoke_unblocks_production": False,
                    "pending_by_category": {"dependency": 1, "artifact": 1, "env": 0, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                },
                "source": {"source_status_summary": GOAL_SNAPSHOT},
                "items": [
                    {
                        "unblock_id": "ml-benchmark-unblock-010",
                        "lane_id": "ML-2",
                        "category": "artifact",
                        "target": "missing_ml1_benchmark_report",
                        "blocker": "missing_ml1_benchmark_report",
                        "priority": 10,
                        "resolved": False,
                        "evidence_paths": [],
                    },
                    {
                        "unblock_id": "ml-benchmark-unblock-002",
                        "lane_id": "ML-2",
                        "category": "dependency",
                        "target": "wave2_ml1_readiness_blocked",
                        "blocker": "wave2_ml1_readiness_blocked",
                        "priority": 2,
                        "resolved": False,
                        "evidence_paths": [],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(critical_path, "validate_contract", lambda *args: "jsonschema+built-in")

    report = critical_path.build_report(report_id="test", rollup_path=rollup_path, status_path=status_path)

    assert [step["target"] for step in report["critical_path"]] == [
        "wave2_ml1_readiness_blocked",
        "missing_ml1_benchmark_report",
    ]


def test_build_report_rejects_rollup_status_source_mismatch(monkeypatch, tmp_path: Path) -> None:
    rollup_path = tmp_path / "rollup.json"
    status_path = tmp_path / "status.json"
    other_status_path = tmp_path / "other-status.json"
    write_rollup(rollup_path, other_status_path)
    status_path.write_text(json.dumps({"source": {"source_status_summary": GOAL_SNAPSHOT}, "items": []}), encoding="utf-8")
    monkeypatch.setattr(critical_path, "validate_contract", lambda *args: "jsonschema+built-in")

    try:
        critical_path.build_report(report_id="test", rollup_path=rollup_path, status_path=status_path)
    except ValueError as exc:
        assert "source alignment failed" in str(exc)
    else:
        raise AssertionError("expected source alignment failure")
