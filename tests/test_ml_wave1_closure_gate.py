import sys
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_closure_gate as gate  # noqa: E402


def test_build_gate_is_open_until_manifest_and_ml1_ready() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = gate.build_gate(
        report_id="test",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=runs / "20260604T-ml-wave1-manifest-publish-receipt.json",
        post_acquisition_go_no_go_path=runs / "20260604T-ml-wave1-post-acquisition-go-no-go-summary.json",
        ml1_readiness_path=runs / "20260604T-ml-wave2-ml1-readiness-probe.json",
        canonical_manifest=runs / "ml-prod-candidate-v1-dataset-manifest.json",
    )

    assert report["wave1_closed"] is False
    assert "missing_external_production_manifest" in report["blockers"]
    assert "missing_or_invalid_canonical_dataset_manifest" in report["blockers"]
    assert report["summary"]["canonical_dataset_manifest_present"] is False
    assert report["source"]["wave1_acquisition_receipt"] == report["configuration"]["wave1_acquisition_receipt"]
    assert report["source"]["wave1_manifest_publish_receipt_validation"] == "jsonschema+built-in"
    assert report["source"]["canonical_dataset_manifest_validation"] == "missing"
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert report["source"]["source_status_summary"]["wave1_closed"] is False
    assert report["source"]["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source"]["source_status_summary"]["failed_checks"] > 0
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["source"]["source_status_summary"]["post_acquisition_expected_vx_policy_valid"] is True
    assert report["summary"]["post_acquisition_expected_vx_policy_valid"] is True
    assert report["source"]["source_status_summary"]["pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source"]["source_status_summary"]["pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source"]["source_status_summary"]["pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source"]["source_status_summary"]["intake_transcript_contract_validation"] == "missing"
    assert report["source"]["source_status_summary"]["intake_transcript_contract_valid"] is False
    assert report["source"]["source_status_summary"]["transcript_contract_valid_for_manifest_publish"] is False
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source"]["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source"]["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "missing"
    assert report["source"]["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source"]["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["source"]["source_status_summary"]["next_required_action"] == report["next_required_action"]
    assert report["source"]["source_status_summary"]["goal_complete"] is False
    assert report["source"]["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert any(
        check["name"] == "post_acquisition_expected_vx_policy_metadata_only_boundary" and check["passed"] is True
        for check in report["checks"]
    )
    assert set(report["source_artifact_hashes"]) == {
        "wave1_go_no_go",
        "wave1_execution_packet",
        "wave1_acquisition_receipt",
        "wave1_manifest_publish_receipt",
        "wave1_post_acquisition_go_no_go",
        "wave2_ml1_readiness",
    }
    for source_hash in report["source_artifact_hashes"].values():
        assert source_hash["path"]
        assert source_hash["sha256"]


def test_render_markdown_includes_next_action() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    report = gate.build_gate(
        report_id="test",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=runs / "20260604T-ml-wave1-manifest-publish-receipt.json",
        post_acquisition_go_no_go_path=runs / "20260604T-ml-wave1-post-acquisition-go-no-go-summary.json",
        ml1_readiness_path=runs / "20260604T-ml-wave2-ml1-readiness-probe.json",
        canonical_manifest=runs / "ml-prod-candidate-v1-dataset-manifest.json",
    )

    markdown = gate.render_markdown(report)

    assert "Next Required Action" in markdown
    assert "Source Fingerprints" in markdown
    assert "Source Status Summary" in markdown
    assert "VX Policy" in markdown
    assert "Run guarded Wave 1 acquisition" in markdown


def test_build_gate_does_not_trust_invalid_complete_manifest_receipt(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    invalid_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    invalid_receipt.write_text(json.dumps({"manifest_publish_complete": True, "blockers": []}), encoding="utf-8")

    report = gate.build_gate(
        report_id="test",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        acquisition_receipt_path=runs / "20260604T-ml-wave1-acquisition-receipt.json",
        manifest_publish_receipt_path=invalid_receipt,
        post_acquisition_go_no_go_path=runs / "20260604T-ml-wave1-post-acquisition-go-no-go-summary.json",
        ml1_readiness_path=runs / "20260604T-ml-wave2-ml1-readiness-probe.json",
        canonical_manifest=runs / "ml-prod-candidate-v1-dataset-manifest.json",
    )

    assert report["wave1_closed"] is False
    assert "wave1_manifest_publish_receipt_valid" in report["blockers"]
    assert "manifest_publish_receipt_incomplete" in report["blockers"]
    assert report["summary"]["manifest_publish_complete"] is False
    assert report["source"]["source_status_summary"]["manifest_publish_complete"] is False
    assert report["source"]["source_status_summary"]["failed_checks"] > 0
