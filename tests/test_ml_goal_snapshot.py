from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_goal_snapshot as snapshot  # noqa: E402


def fake_requirements() -> list[dict]:
    def requirement(
        requirement_id: str,
        *,
        phase: str = "02-ml1-candidate-quality",
        status: str = "missing_evidence",
        phase_state: str = "blocked_upstream_evidence",
        guard: str = "TAMANDUA_ALLOW_ML_TRAINING",
        evidence_refs: list[str],
        evidence_items: list[dict] | None = None,
    ) -> dict:
        evidence = evidence_items or [
            {"ref": ref, "type": "file", "present": False, "usable": False, "status": "missing"}
            for ref in evidence_refs
        ]
        return {
            "id": requirement_id,
            "phase": phase,
            "required_evidence": evidence_refs,
            "platform_status": "proven" if status == "proven" else "missing",
            "platform_blockers": [],
            "status": status,
            "phase_state": phase_state,
            "execute_guard_env": guard,
            "pending_targets": [],
            "evidence": evidence,
            "evidence_state": "proven" if status == "proven" else "not_proven",
        }

    return [
        requirement(
            "wave1_governed_acquisition",
            phase="01-wave1-manifest-publication",
            phase_state="ready_validation_only",
            guard="TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            evidence_refs=["w1_transcript.json", "w1_receipt.json"],
            evidence_items=[
                {"ref": "w1_transcript.json", "type": "file", "present": True, "usable": False, "status": "invalid_content"},
                {"ref": "w1_receipt.json", "type": "file", "present": True, "usable": False, "status": "blocked_artifact"},
            ],
        ),
        requirement(
            "wave1_sanitized_manifest",
            phase="01-wave1-manifest-publication",
            phase_state="ready_validation_only",
            guard="TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            evidence_refs=["publish_receipt.json", "acceptance.json", "dataset.json"],
            evidence_items=[
                {"ref": "publish_receipt.json", "type": "file", "present": True, "usable": False, "status": "blocked_artifact"},
                {"ref": "acceptance.json", "type": "file", "present": True, "usable": False, "status": "blocked_artifact"},
                {"ref": "dataset.json", "type": "file", "present": False, "usable": False, "status": "missing"},
            ],
        ),
        requirement("ml1_model_quality", evidence_refs=["ml1.json"]),
        requirement("ml1_model_contract_and_card", evidence_refs=["contract.json", "card.md"]),
        requirement("ml2_pytorch_onnx_parity", phase="03-onnx-agent-parity", guard="TAMANDUA_ALLOW_ML_PARITY", evidence_refs=["model.onnx", "ml2.json"]),
        requirement("ml3_agent_onnx_parity", phase="03-onnx-agent-parity", guard="TAMANDUA_ALLOW_ML_PARITY", evidence_refs=["model.onnx", "ml3.json"]),
        requirement("ml4_service_benchmark", phase="04-service-benchmark", guard="TAMANDUA_ALLOW_ML_SERVICE_BENCH", evidence_refs=["ml4.json"]),
        requirement("ml5_tamandua_replay", phase="05-platform-replay", guard="TAMANDUA_ALLOW_ML_PIPELINE_REPLAY", evidence_refs=["ml5.json"]),
        requirement("ml6_cross_time_holdout", phase="06-cross-time-holdout", guard="TAMANDUA_ALLOW_ML_HOLDOUT", evidence_refs=["ml6.json"]),
        requirement(
            "public_claim_evidence_boundary",
            phase="00-public-claim-boundary",
            status="proven",
            phase_state="evidence_exists",
            guard="",
            evidence_refs=["tools/detection_validation/ml_public_claims_guard.py"],
            evidence_items=[
                {
                    "ref": "tools/detection_validation/ml_public_claims_guard.py",
                    "type": "file",
                    "present": True,
                    "usable": True,
                    "status": "usable",
                }
            ],
        ),
    ]


def fake_execution_sequence() -> list[dict]:
    return [
        {
            "phase": "01-wave1-manifest-publication",
            "validation_launcher": "wave_1_real_acquisition_launcher.ps1",
            "execute_launcher": "wave_1_real_acquisition_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "claim_boundary": "Runs governed acquisition only in the isolated lab.",
        },
        {
            "phase": "02-ml1-candidate-quality",
            "validation_launcher": "wave_2_ml1_candidate_launcher.ps1",
            "execute_launcher": "wave_2_ml1_candidate_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
            "claim_boundary": "Runs candidate training only after Wave 1.",
        },
        {
            "phase": "03-onnx-agent-parity",
            "validation_launcher": "wave_2_ml2_ml3_parity_launcher.ps1",
            "execute_launcher": "wave_2_ml2_ml3_parity_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_PARITY",
            "claim_boundary": "Runs parity only after ML-1.",
        },
        {
            "phase": "04-service-benchmark",
            "validation_launcher": "wave_2_ml4_service_launcher.ps1",
            "execute_launcher": "wave_2_ml4_service_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
            "claim_boundary": "Runs service benchmark only after upstream evidence.",
        },
        {
            "phase": "05-platform-replay",
            "validation_launcher": "wave_3_ml5_pipeline_launcher.ps1",
            "execute_launcher": "wave_3_ml5_pipeline_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
            "claim_boundary": "Runs platform replay only after parity and service evidence.",
        },
        {
            "phase": "06-cross-time-holdout",
            "validation_launcher": "wave_3_ml6_holdout_launcher.ps1",
            "execute_launcher": "wave_3_ml6_holdout_launcher.ps1 -Execute",
            "execute_guard_env": "TAMANDUA_ALLOW_ML_HOLDOUT",
            "claim_boundary": "Runs holdout only after cutoff and candidate evidence.",
        },
    ]


def test_build_report_keeps_goal_incomplete(monkeypatch, tmp_path: Path) -> None:
    master_path = tmp_path / "20260604T-ml-execution-master-handoff.json"
    master_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(snapshot, "validate_contract", lambda *args: "built-in")
    expected = snapshot.goal_snapshot()

    def fake_load_json(path: Path) -> dict:
        assert path == master_path
        return {
            "summary": {
                "goal_complete": expected["goal_complete"],
                "completion_state": expected["completion_state"],
                "goal_missing_requirements": expected["goal_missing_requirements"],
                "goal_required_evidence_total": expected["goal_required_evidence_total"],
                "goal_present_required_evidence": expected["goal_present_required_evidence"],
                "goal_usable_required_evidence": expected["goal_usable_required_evidence"],
                "goal_missing_required_evidence": expected["goal_missing_required_evidence"],
                "goal_unusable_present_required_evidence": expected["goal_unusable_present_required_evidence"],
                "next_unproven_requirement_id": expected["next_unproven_requirement_id"],
                "next_unproven_requirement_phase": expected["next_unproven_requirement_phase"],
                "next_unproven_execute_guard_env": expected["next_unproven_execute_guard_env"],
                "missing_requirement_ids": expected["missing_requirement_ids"],
                "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
                "wave1_pre_execution_transcript_contract_valid_before_run": False,
                "wave1_pre_execution_transcript_contract_missing_before_run": True,
                "wave1_acceptance_intake_transcript_contract_validation": "failed",
                "wave1_acceptance_intake_transcript_contract_valid": False,
                "wave1_transcript_contract_valid_for_manifest_publish": False,
                "wave1_acquisition_transcript_guarded_run_command_packet_sha256": "",
                "wave1_acquisition_transcript_stdout_sha256": "",
                "wave1_acquisition_transcript_stderr_sha256": "",
                "wave1_manifest_transcript_guarded_run_command_packet_sha256": "",
                "wave1_manifest_transcript_stdout_sha256": "",
                "wave1_manifest_transcript_stderr_sha256": "",
                "wave1_transcript_hashes_match_between_receipts": True,
                "wave1_goal_snapshot_anchor_check_passed": True,
            },
            "execution_sequence": fake_execution_sequence(),
            "goal_completion_audit": {
                "requirements": fake_requirements(),
                "evidence_status_summary": expected["evidence_status_summary"],
                "next_unproven_requirement": expected["next_unproven_requirement"],
            },
        }

    monkeypatch.setattr(snapshot, "load_json", fake_load_json)
    report = snapshot.build_report(report_id="test", master_handoff_path=master_path)

    assert report["api_version"] == "tamandua.io/ml-goal-snapshot/v1"
    assert report["ready_for_completion_claim"] is False
    assert report["goal"]["goal_complete"] is False
    assert report["goal"]["completion_state"] == "partial_evidence"
    assert report["goal"]["goal_missing_requirements"] == 9
    assert report["goal"]["goal_required_evidence_total"] == 16
    assert report["goal"]["goal_usable_required_evidence"] == 1
    assert report["goal"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["goal"]["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert len(report["goal"]["requirement_evidence_matrix"]) == 10
    assert report["source_status_summary"]["requirement_matrix_items"] == 10
    assert report["source_status_summary"]["requirement_matrix_not_proven"] == 9
    assert report["source_status_summary"]["requirement_matrix_proven"] == 1
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "failed"
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["source_status_summary"]["wave1_acquisition_transcript_stdout_sha256"] == ""
    assert report["source_status_summary"]["wave1_manifest_transcript_stdout_sha256"] == ""
    assert report["source_status_summary"]["wave1_transcript_hashes_match_between_receipts"] is True
    assert report["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["goal"]["requirement_evidence_matrix"][0]["command_available"] is True
    assert report["goal"]["requirement_evidence_matrix"][0]["validation_command"].endswith("wave_1_real_acquisition_launcher.ps1")
    assert report["goal"]["requirement_evidence_matrix"][0]["execute_command"].endswith(
        "wave_1_real_acquisition_launcher.ps1 -Execute"
    )
    assert report["source_status_summary"]["mismatched_snapshot_fields"] == []
    assert report["source_status_summary"]["failed_checks"] == 0
    assert all(check["passed"] for check in report["checks"])

    markdown = snapshot.render_markdown(report)
    assert "## Missing Requirements" in markdown
    assert "## Requirement Evidence Matrix" in markdown
    assert "`wave1_governed_acquisition`" in markdown
    assert "`TAMANDUA_ALLOW_ML_REAL_ACQUISITION`" in markdown
