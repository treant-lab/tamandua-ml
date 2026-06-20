import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_acceptance_checklist as checklist  # noqa: E402


def test_build_checklist_blocks_until_real_wave1_artifacts_exist() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_consistency = json.loads(
        (runs / "20260604T-ml-wave1-execution-packet-consistency.json").read_text(encoding="utf-8")
    )
    lab_run_intake = json.loads((runs / "20260604T-ml-wave1-lab-run-intake.json").read_text(encoding="utf-8"))
    lab_run_intake_summary = lab_run_intake["summary"]

    report = checklist.build_checklist(
        report_id="test",
        packet_consistency_path=runs / "20260604T-ml-wave1-execution-packet-consistency.json",
        lab_run_intake_path=runs / "20260604T-ml-wave1-lab-run-intake.json",
        lab_transcript_template_path=runs / "20260604T-ml-wave1-real-acquisition-transcript.template.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=runs / "20260604T-ml-wave1-manifest-publish-receipt.json",
        closure_gate_path=runs / "20260604T-ml-wave1-closure-gate.json",
        ml1_readiness_path=runs / "20260604T-ml-wave2-ml1-readiness-probe.json",
        canonical_manifest_path=runs / "ml-prod-candidate-v1-dataset-manifest.json",
    )

    assert report["accepted_for_ml1"] is False
    assert report["summary"]["packet_consistent"] is bool(packet_consistency.get("consistent"))
    assert report["summary"]["lab_run_intake_ready"] is False
    assert report["summary"]["lab_transcript_template_ready"] is True
    assert report["summary"]["canonical_dataset_manifest_present"] is False
    assert report["configuration"]["wave1_lab_transcript_template"].endswith(
        "20260604T-ml-wave1-real-acquisition-transcript.template.json"
    )
    assert report["source"]["wave1_lab_run_intake"] == report["configuration"]["wave1_lab_run_intake"]
    assert report["source"]["wave1_lab_run_intake_validation"] == "jsonschema+built-in"
    assert report["source"]["canonical_dataset_manifest_validation"] == "missing"
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert report["source"]["source_status_summary"]["blocker_count"] == len(report["blockers"])
    assert report["source"]["source_status_summary"]["accepted_for_ml1"] is False
    assert report["source"]["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source"]["source_status_summary"]["criteria_count"] == len(report["acceptance_criteria"])
    assert report["source"]["source_status_summary"]["failed_criteria"] > 0
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["source"]["source_status_summary"]["closure_expected_vx_policy_valid"] is True
    assert report["source"]["source_status_summary"]["expected_vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["source"]["source_status_summary"]["pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source"]["source_status_summary"]["pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source"]["source_status_summary"]["pre_execution_transcript_contract_missing_before_run"] is True
    assert (
        report["source"]["source_status_summary"]["intake_transcript_contract_validation"]
        == lab_run_intake_summary["transcript_contract_validation"]
    )
    assert (
        report["source"]["source_status_summary"]["intake_transcript_contract_valid"]
        is lab_run_intake_summary["transcript_contract_valid"]
    )
    assert report["source"]["source_status_summary"]["transcript_contract_valid_for_manifest_publish"] is False
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert (
        report["source"]["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"]
        == lab_run_intake_summary["transcript_contract_validation"]
    )
    assert (
        report["source"]["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"]
        is lab_run_intake_summary["transcript_contract_valid"]
    )
    assert report["source"]["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["summary"]["closure_expected_vx_policy_valid"] is True
    assert any(
        check["name"] == "closure_expected_vx_policy_metadata_only_boundary" and check["passed"] is True
        for check in report["checks"]
    )
    assert any(
        item["name"] == "closure_expected_vx_policy_metadata_only" and item["passed"] is True
        for item in report["acceptance_criteria"]
    )
    assert report["source"]["source_status_summary"]["next_required_action"] == report["next_required_action"]
    assert report["source"]["source_status_summary"]["goal_complete"] is False
    assert report["source"]["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert set(report["source_artifact_hashes"]) == {
        "execution_packet_consistency",
        "wave1_lab_run_intake",
        "wave1_lab_transcript_template",
        "acquisition_receipt",
        "manifest_publish_receipt",
        "closure_gate",
        "ml1_readiness",
    }
    for source_hash in report["source_artifact_hashes"].values():
        assert source_hash["path"]
        assert source_hash["sha256"]
    assert "lab_run_intake_not_ready_for_post_acquisition_refresh" in report["blockers"]
    assert "missing_or_invalid_canonical_dataset_manifest" in report["blockers"]
    assert "Run guarded Wave 1 acquisition" in report["next_required_action"]


def test_build_checklist_fails_when_packet_consistency_drifts(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet-consistency.json"
    drifted = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted["consistent"] = False
    drifted["blockers"] = ["packet_command_mismatch"]
    drifted["summary"]["command_mismatches"] = 1
    drifted["checks"][-1]["passed"] = False
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet-consistency.json"
    drifted_path.write_text(json.dumps(drifted), encoding="utf-8")

    report = checklist.build_checklist(
        report_id="test",
        packet_consistency_path=drifted_path,
        lab_run_intake_path=runs / "20260604T-ml-wave1-lab-run-intake.json",
        lab_transcript_template_path=runs / "20260604T-ml-wave1-real-acquisition-transcript.template.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=runs / "20260604T-ml-wave1-manifest-publish-receipt.json",
        closure_gate_path=runs / "20260604T-ml-wave1-closure-gate.json",
        ml1_readiness_path=runs / "20260604T-ml-wave2-ml1-readiness-probe.json",
        canonical_manifest_path=runs / "ml-prod-candidate-v1-dataset-manifest.json",
    )

    assert report["accepted_for_ml1"] is False
    assert "execution_packet_consistency_not_green" in report["blockers"]
