from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_post_acquisition_go_no_go_summary as summary  # noqa: E402


def _goal_evidence_snapshot() -> dict:
    return {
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
        "transcript_contract_validation_before_run": "missing",
        "transcript_contract_valid_before_run": False,
        "transcript_contract_missing_before_run": True,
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
            "pending_targets": ["manifest_publish_receipt_incomplete", "missing_canonical_dataset_manifest"],
            "required_evidence": ["wave1 transcript", "acquisition receipt"],
            "missing_or_unusable_evidence": ["wave1 transcript", "acquisition receipt"],
        },
    }


def _expected_vx_policy() -> dict:
    return {
        "vx_inventory_ref": "docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json",
        "vx_inventory_metadata_only": True,
        "vx_samples_in_training_splits": False,
        "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "vx_archive_download_guard_must_be_unset": True,
        "operator_note": (
            "Wave 1 records the VX InTheWild inventory as metadata-only holdout context. "
            "It must not download VX archives or include VX samples in train/val/test splits."
        ),
    }


def test_build_report_marks_manifest_publish_go(monkeypatch, tmp_path: Path) -> None:
    paths = {
        "guarded": tmp_path / "20260604T-ml-wave1-guarded-run-command-packet.json",
        "intake": tmp_path / "20260604T-ml-wave1-lab-run-intake.json",
        "acquisition": tmp_path / "20260604T-ml-wave1-acquisition-receipt.json",
        "manifest": tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json",
    }
    for path in paths.values():
        path.write_text("{}", encoding="utf-8")

    production_manifest = r"D:\lab\production\manifest.json"
    canonical_manifest = r"D:\repo\docs\benchmarks\runs\ml-prod-candidate-v1-dataset-manifest.json"
    publish_command = r"& 'docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_manifest_publish_launcher.ps1' -Execute"
    guarded = {"source_status_summary": _goal_evidence_snapshot()}
    intake = {
        "ready_for_post_acquisition_refresh": True,
        "source": {
            "source_status_summary": {
                "transcript_present": True,
                "transcript_valid": True,
                "transcript_contract_validation": "jsonschema+built-in",
                "transcript_contract_valid": True,
                "execute_succeeded": True,
                "production_manifest_present": True,
            }
        },
    }
    acquisition = {
        "ready_for_manifest_publish": True,
        "blockers": [],
        "vx_policy": _expected_vx_policy(),
        "source_status_summary": {
            "production_manifest_outside_repo": True,
            "production_manifest_exists": True,
            "production_manifest_shape_valid": True,
            "canonical_dataset_manifest_absent_before_publish": True,
            "acquisition_transcript_vx_policy_valid": True,
            "acquisition_transcript_vx_samples_in_training_splits": False,
            "acquisition_transcript_guarded_run_command_packet_sha256": "a" * 64,
            "acquisition_transcript_stdout_sha256": "b" * 64,
            "acquisition_transcript_stderr_sha256": "c" * 64,
        },
        "configuration": {
            "production_manifest": production_manifest,
            "canonical_dataset_manifest": canonical_manifest,
        },
    }
    manifest = {
        "manifest_publish_complete": False,
        "blockers": [],
        "vx_policy": _expected_vx_policy(),
        "source_status_summary": {
            "canonical_dataset_manifest_exists": False,
            "acquisition_transcript_vx_policy_valid": True,
            "acquisition_transcript_vx_samples_in_training_splits": False,
            "acquisition_transcript_guarded_run_command_packet_sha256": "a" * 64,
            "acquisition_transcript_stdout_sha256": "b" * 64,
            "acquisition_transcript_stderr_sha256": "c" * 64,
        },
        "configuration": {
            "production_manifest": production_manifest,
            "canonical_dataset_manifest": canonical_manifest,
            "publish_command": publish_command,
            "publish_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
        },
    }
    by_path = {paths["guarded"]: guarded, paths["intake"]: intake, paths["acquisition"]: acquisition, paths["manifest"]: manifest}
    monkeypatch.setattr(summary, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(summary, "load_json", lambda path: by_path[path])

    report = summary.build_report(
        report_id="test",
        guarded_run_command_packet_path=paths["guarded"],
        lab_run_intake_path=paths["intake"],
        acquisition_receipt_path=paths["acquisition"],
        manifest_publish_receipt_path=paths["manifest"],
    )

    assert report["operator_decision"]["ready_for_manifest_publish_go_no_go"] is True
    assert report["operator_decision"]["decision"] == "go_for_guarded_manifest_publish"
    assert report["operator_decision"]["validation_command"] == publish_command.replace(" -Execute", "")
    assert report["operator_decision"]["authorization_inputs_sha256"]
    assert set(report["source_artifact_hashes"]) == {
        "guarded_run_command_packet",
        "lab_run_intake",
        "acquisition_receipt",
        "manifest_publish_receipt",
    }
    expected_hash_paths = {
        "guarded_run_command_packet": paths["guarded"],
        "lab_run_intake": paths["intake"],
        "acquisition_receipt": paths["acquisition"],
        "manifest_publish_receipt": paths["manifest"],
    }
    for artifact_name, path in expected_hash_paths.items():
        assert report["source_artifact_hashes"][artifact_name]["path"] == str(path)
        assert report["source_artifact_hashes"][artifact_name]["sha256"]
    assert report["operator_sequence"][0]["mode"] == "validation_only"
    assert report["operator_sequence"][0]["required_env"] == {}
    assert report["operator_sequence"][1]["mode"] == "guarded_execute"
    assert report["operator_sequence"][1]["data_root_set_command"] == r"$env:TAMANDUA_ML_DATA_ROOT = 'D:\lab'"
    assert report["operator_sequence"][1]["required_env"] == {
        "TAMANDUA_ML_DATA_ROOT": r"D:\lab",
        "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1",
    }
    assert report["source_status_summary"]["validation_command_no_execute"] is True
    assert report["source_status_summary"]["publish_command_has_execute"] is True
    assert report["source_status_summary"]["pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["intake_transcript_contract_validation"] == "jsonschema+built-in"
    assert report["source_status_summary"]["intake_transcript_contract_valid"] is True
    assert report["source_status_summary"]["transcript_contract_valid_for_manifest_publish"] is True
    assert report["source_status_summary"]["transcript_hashes_match_between_receipts"] is True
    assert report["source_status_summary"]["acquisition_transcript_stdout_sha256"] == "b" * 64
    assert report["source_status_summary"]["manifest_transcript_stdout_sha256"] == "b" * 64
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "jsonschema+built-in"
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is True
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is True
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["source_status_summary"]["acquisition_receipt_expected_vx_policy_valid"] is True
    assert report["source_status_summary"]["manifest_receipt_expected_vx_policy_valid"] is True
    assert report["source_status_summary"]["expected_vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["source_status_summary"]["vx_policy_ready_for_manifest_publish"] is True
    assert report["source_status_summary"]["vx_samples_in_training_splits"] is False
    assert any(check["name"] == "vx_policy_ready_for_manifest_publish" for check in report["checks"])
    assert any(
        check["name"] == "transcript_contract_valid_for_manifest_publish" and check["passed"] is True
        for check in report["checks"]
    )
    assert any(check["name"] == "expected_vx_policy_metadata_only_boundary" and check["passed"] is True for check in report["checks"])
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["blocker_count"] == 0
    assert report["source_status_summary"]["goal_complete"] is False
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
