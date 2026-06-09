from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_execution_matrix as matrix  # noqa: E402


GOAL_SNAPSHOT = {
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


def test_build_report_contains_all_benchmark_lanes(tmp_path: Path, monkeypatch) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    handoff = runs / "handoff"
    handoff.mkdir()
    for launcher in [
        "wave_2_ml1_candidate_launcher.ps1",
        "wave_2_ml2_ml3_parity_launcher.ps1",
        "wave_2_ml4_service_launcher.ps1",
        "wave_3_ml5_pipeline_launcher.ps1",
        "wave_3_ml6_holdout_launcher.ps1",
    ]:
        (handoff / launcher).write_text("# launcher\n", encoding="utf-8")

    execution_status = runs / "status.json"
    execution_status.write_text('{"next_actions":[]}', encoding="utf-8")
    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n", encoding="utf-8")
    audit = runs / "audit.json"
    audit.write_text("{}", encoding="utf-8")
    packages = runs / "packages.json"
    packages.write_text(
        """
        {
          "source": {
            "source_status_summary": {
              "goal_complete": false,
              "completion_state": "partial_evidence",
              "goal_snapshot_anchor_check_passed": true,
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
                "by_status": {"blocked_artifact": 3, "missing": 12, "usable": 1}
              },
              "next_unproven_requirement": {
                "id": "wave1_governed_acquisition",
                "phase": "01-wave1-manifest-publication",
                "phase_state": "ready_validation_only",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "pending_targets": ["manifest_publish_receipt_incomplete"],
                "required_evidence": ["wave1-transcript.json"],
                "missing_or_unusable_evidence": ["wave1-transcript.json"]
              }
            }
          },
          "claims": [
            {"claim_id": "ml-ready", "claim_status": "ready_validation_only"},
            {"claim_id": "ml-blocked", "claim_status": "blocked_artifact"},
            {"claim_id": "ml-evidence", "claim_status": "evidence_exists"}
          ]
        }
        """,
        encoding="utf-8",
    )
    (runs / "20260604T-ml-wave2-ml1-readiness-probe.json").write_text(
        '{"ready_for_ml1_candidate": false, "blockers": ["missing_canonical_dataset_manifest"]}',
        encoding="utf-8",
    )
    (runs / "20260604T-ml-wave2-ml2-ml3-readiness-probe.json").write_text(
        '{"ready_for_ml2_ml3_parity": false, "blockers": ["missing_candidate_onnx_model"]}',
        encoding="utf-8",
    )
    (runs / "20260604T-ml-wave2-ml4-readiness-probe.json").write_text(
        '{"ready_for_ml4_service_benchmark": false, "blockers": ["missing_env:TAMANDUA_ML_API_KEY"]}',
        encoding="utf-8",
    )
    (runs / "20260604T-ml-wave3-ml5-readiness-probe.json").write_text(
        '{"ready_for_ml5_pipeline_replay": false, "blockers": ["wave2_ml4_readiness_blocked"]}',
        encoding="utf-8",
    )
    (runs / "20260604T-ml-wave3-ml6-readiness-probe.json").write_text(
        '{"ready_for_ml6_holdout": false, "blockers": ["missing_env:TAMANDUA_ML_TRAINING_CUTOFF"]}',
        encoding="utf-8",
    )
    (runs / "20260604T-ml1-smoke.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(matrix, "DEFAULT_RUNS", runs)
    monkeypatch.setattr(
        matrix,
        "validate_artifact",
        lambda path, schema, validator: (path.exists(), "jsonschema+built-in" if path.suffix == ".json" and path.exists() else ("exists" if path.exists() else "missing")),
    )

    report = matrix.build_report(
        report_id="test",
        benchmark_plan=plan,
        platform_readiness_audit=audit,
        parallel_work_packages=packages,
        execution_status=execution_status,
        handoff_dir=handoff,
    )

    assert report["summary"]["total_lanes"] == 7
    assert {lane["lane_id"] for lane in report["lanes"]} == {"ML-0", "ML-1", "ML-2", "ML-3", "ML-4", "ML-5", "ML-6"}
    assert report["summary"]["blocked"] == 6
    assert report["summary"]["evidence_usable_for_goal"] == 0
    assert report["lanes"][0]["current_status"] == "evidence_exists"
    assert report["lanes"][0]["evidence_status"] == "smoke_artifact"
    assert report["lanes"][0]["evidence_usable_for_goal"] is False
    assert report["lanes"][0]["current_evidence"][0]["evidence_status"] == "smoke_artifact"
    assert report["lanes"][0]["current_evidence"][0]["evidence_usable_for_goal"] is False
    assert any(lane["scope"] == "platform_replay" for lane in report["lanes"])
    ml4_lane = next(lane for lane in report["lanes"] if lane["lane_id"] == "ML-4")
    ml2_lane = next(lane for lane in report["lanes"] if lane["lane_id"] == "ML-2")
    assert any(
        evidence["name"] == "candidate_ml2_report"
        and evidence["path"].endswith("ml-prod-candidate-v1-ml2-onnx-parity.json")
        for evidence in ml2_lane["current_evidence"]
    )
    assert any(
        evidence["path"].endswith("ml-prod-candidate-v1-ml4-api.json")
        for evidence in ml4_lane["current_evidence"]
    )
    assert not any(
        evidence["path"].endswith("ml-prod-candidate-v1-ml4-service.json")
        for evidence in ml4_lane["current_evidence"]
    )
    assert report["source"]["benchmark_plan_validation"] == "exists"
    assert report["source"]["source_status_summary"]["source_inputs_valid"] == 4
    assert report["source"]["source_status_summary"]["lanes_with_execute_guards"] == 6
    assert report["source"]["source_status_summary"]["lane_evidence_usable_for_goal"] == 0
    assert report["source"]["source_status_summary"]["current_evidence_usable_for_goal"] == 0
    assert report["source"]["source_status_summary"]["standalone_detection_lanes"] == 1
    assert report["source"]["source_status_summary"]["agent_onnx_detection_lanes"] == 2
    assert report["source"]["source_status_summary"]["tamandua_detection_lanes"] == 3
    assert report["source"]["source_status_summary"]["standalone_detection_surface_covered"] is True
    assert report["source"]["source_status_summary"]["agent_onnx_detection_surface_covered"] is True
    assert report["source"]["source_status_summary"]["tamandua_detection_surface_covered"] is True
    assert report["source"]["source_status_summary"]["benchmark_detection_surface_contract_ready"] is True
    assert report["source"]["source_parallel_work_summary"]["ready_validation_only_claim_ids"] == ["ml-ready"]
    assert report["summary"]["upstream_ready_validation_only"] == 1
    assert report["summary"]["upstream_blocked"] == 1
    assert report["summary"]["standalone_detection_lanes"] == 1
    assert report["summary"]["agent_onnx_detection_lanes"] == 2
    assert report["summary"]["tamandua_detection_lanes"] == 3
    assert report["summary"]["standalone_detection_surface_covered"] is True
    assert report["summary"]["agent_onnx_detection_surface_covered"] is True
    assert report["summary"]["tamandua_detection_surface_covered"] is True
    assert report["summary"]["benchmark_detection_surface_contract_ready"] is True
    assert next(lane for lane in report["lanes"] if lane["lane_id"] == "ML-1")["benchmark_modality"] == {
        "mode": "standalone_model_detection",
        "execution_surface": "python_model",
        "detection_target": "model_verdict",
        "integration_level": "standalone",
        "requires_candidate_model": True,
        "requires_agent_onnx": False,
        "requires_tamandua_integration": False,
    }
    assert next(lane for lane in report["lanes"] if lane["lane_id"] == "ML-5")["benchmark_modality"]["mode"] == "tamandua_end_to_end_replay"
