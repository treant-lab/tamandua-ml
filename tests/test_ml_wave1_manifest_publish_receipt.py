import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_manifest_publish_receipt as receipt  # noqa: E402
import publish_dataset_manifest as publisher  # noqa: E402


def ready_acquisition_receipt(
    *,
    production_manifest: Path | str = "D:\\treant\\tamandua_ml_lab_data\\production\\manifest.json",
    canonical_manifest: Path | str = "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    sample_count: int = 3,
) -> dict:
    split_counts = {"train": 1, "validation": 1, "test": 1} if sample_count else {"train": 0, "validation": 0, "test": 0}
    return {
        "api_version": "tamandua.io/ml-wave1-acquisition-receipt/v1",
        "kind": "MLWave1AcquisitionReceipt",
        "metadata": {
            "report_id": "test",
            "generated_at": "2026-06-04T00:00:00+00:00",
            "created_by": "tamandua-ml-wave1-acquisition-receipt",
            "claim_boundary": "No-execution Wave 1 acquisition receipt only. Does not publish manifests.",
        },
        "source_status_summary": {
            "wave1_execution_packet_validated": True,
            "acquisition_readiness_validated": True,
            "wave1_lab_run_intake_validated": True,
            "acquisition_readiness_passed": True,
            "lab_run_intake_ready_for_post_acquisition_refresh": True,
            "acquisition_transcript_present": True,
            "acquisition_transcript_valid": True,
            "acquisition_transcript_validation": "jsonschema+built-in",
            "acquisition_transcript_execute_returncode": 0,
            "acquisition_transcript_execute_succeeded": True,
            "acquisition_transcript_guarded_run_command_packet_ref": "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json",
            "acquisition_transcript_acquisition_command_sha256": "a" * 64,
            "acquisition_transcript_guarded_run_command_packet_sha256": "b" * 64,
            "acquisition_transcript_stdout_sha256": "c" * 64,
            "acquisition_transcript_stderr_sha256": "d" * 64,
            "acquisition_transcript_vx_policy_valid": True,
            "acquisition_transcript_vx_inventory_metadata_only": True,
            "acquisition_transcript_vx_samples_in_training_splits": False,
            "acquisition_transcript_vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "acquisition_transcript_vx_archive_download_guard_must_be_unset": True,
            "expected_vx_inventory_ref": "docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json",
            "expected_vx_inventory_metadata_only": True,
            "expected_vx_samples_in_training_splits": False,
            "expected_vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "expected_vx_archive_download_guard_must_be_unset": True,
            "production_manifest_outside_repo": True,
            "production_manifest_exists": True,
            "canonical_dataset_manifest_absent_before_publish": True,
            "production_manifest_shape_valid": True,
            "sample_count": sample_count,
            "train": split_counts["train"],
            "validation": split_counts["validation"],
            "test": split_counts["test"],
            "check_count": 13,
            "passed_checks": 13,
            "failed_checks": 0,
            "blocker_count": 0,
            "blockers": [],
            "ready_for_manifest_publish": True,
        },
        "vx_policy": {
            "vx_inventory_ref": "docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json",
            "vx_inventory_metadata_only": True,
            "vx_samples_in_training_splits": False,
            "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "vx_archive_download_guard_must_be_unset": True,
            "operator_note": (
                "Wave 1 records the VX InTheWild inventory as metadata-only holdout context. "
                "It must not download VX archives or include VX samples in train/val/test splits."
            ),
        },
        "source": {
            "wave1_execution_packet": "docs/benchmarks/runs/20260604T-ml-wave1-execution-packet.json",
            "wave1_execution_packet_validation": "jsonschema+built-in",
            "wave1_lab_run_intake": "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
            "wave1_lab_run_intake_validation": "jsonschema+built-in",
            "wave1_acquisition_transcript": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
            "wave1_acquisition_transcript_validation": "jsonschema+built-in",
            "acquisition_readiness": "docs/benchmarks/runs/20260604T-ml-acquisition-readiness.json",
            "acquisition_readiness_validation": "jsonschema+built-in",
        },
        "ready_for_manifest_publish": True,
        "blockers": [],
        "configuration": {
            "production_manifest": str(production_manifest),
            "canonical_dataset_manifest": str(canonical_manifest),
            "publish_command": "& 'docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_manifest_publish_launcher.ps1' -Execute",
            "publish_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
        },
        "summary": {
            "sample_count": sample_count,
            "train": split_counts["train"],
            "validation": split_counts["validation"],
            "test": split_counts["test"],
        },
        "checks": [
            {"name": "execution_packet_valid", "passed": True, "detail": ""},
            {"name": "lab_run_intake_valid", "passed": True, "detail": ""},
            {"name": "lab_run_intake_ready_for_post_acquisition_refresh", "passed": True, "detail": ""},
            {"name": "acquisition_transcript_present", "passed": True, "detail": ""},
            {"name": "acquisition_transcript_valid", "passed": True, "detail": ""},
            {"name": "acquisition_transcript_execute_succeeded", "passed": True, "detail": ""},
            {"name": "acquisition_transcript_vx_policy_valid", "passed": True, "detail": ""},
            {"name": "expected_vx_policy_metadata_only_boundary", "passed": True, "detail": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"},
            {"name": "acquisition_readiness_valid", "passed": True, "detail": ""},
            {"name": "production_manifest_outside_repo", "passed": True, "detail": ""},
            {"name": "production_manifest_exists", "passed": True, "detail": ""},
            {"name": "canonical_dataset_manifest_absent_before_publish", "passed": True, "detail": ""},
            {"name": "production_manifest_shape_valid", "passed": True, "detail": ""},
        ],
    }


def production_manifest() -> dict:
    return {
        "created_at": "2026-06-04T00:00:00+00:00",
        "splits": {
            "train": [{"sha256": "a" * 64, "label": "malware"}],
            "val": [{"sha256": "b" * 64, "label": "goodware"}],
            "test": [{"sha256": "c" * 64, "label": "malware"}],
        },
    }


def test_build_receipt_blocks_without_manifests(tmp_path: Path) -> None:
    acquisition_receipt = tmp_path / "20260604T-ml-wave1-acquisition-receipt.json"
    production_path = tmp_path / "missing" / "manifest.json"
    canonical_path = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    acquisition_receipt.write_text(
        json.dumps(
            ready_acquisition_receipt(
                production_manifest=production_path,
                canonical_manifest=canonical_path,
                sample_count=0,
            )
        ),
        encoding="utf-8",
    )

    report = receipt.build_receipt(
        report_id="test",
        acquisition_receipt=acquisition_receipt,
        production_manifest=production_path,
        canonical_manifest=canonical_path,
    )

    assert report["manifest_publish_complete"] is False
    assert "missing_external_production_manifest" in report["blockers"]
    assert "missing_canonical_dataset_manifest" in report["blockers"]
    assert "wave_1_manifest_publish_launcher.ps1" in report["configuration"]["publish_command"]
    assert report["configuration"]["publish_command_sha256"] == hashlib.sha256(
        report["configuration"]["publish_command"].encode("utf-8")
    ).hexdigest()
    assert "publish_dataset_manifest.py" not in report["configuration"]["publish_command"]
    assert report["source_status_summary"]["manifest_publish_complete"] is False
    assert report["source_status_summary"]["acquisition_transcript_guarded_run_command_packet_sha256"] == "b" * 64
    assert report["source_status_summary"]["acquisition_transcript_stdout_sha256"] == "c" * 64
    assert report["source_status_summary"]["acquisition_transcript_stderr_sha256"] == "d" * 64
    assert report["source_status_summary"]["production_manifest_exists"] is False
    assert report["source_status_summary"]["production_manifest_sha256"] == ""
    assert report["source_status_summary"]["canonical_dataset_manifest_exists"] is False
    assert report["source_status_summary"]["canonical_dataset_manifest_sha256"] == ""
    assert report["source_status_summary"]["blocker_count"] == 2


def test_build_receipt_completes_when_canonical_matches_external(tmp_path: Path) -> None:
    acquisition_receipt = tmp_path / "20260604T-ml-wave1-acquisition-receipt.json"
    production_path = tmp_path / "lab" / "production" / "manifest.json"
    production_path.parent.mkdir(parents=True)
    production = production_manifest()
    production_path.write_text(json.dumps(production), encoding="utf-8")
    canonical_path = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    acquisition_receipt.write_text(
        json.dumps(ready_acquisition_receipt(production_manifest=production_path, canonical_manifest=canonical_path)),
        encoding="utf-8",
    )
    canonical = publisher.build_contract_manifest(
        production,
        source_manifest_path=production_path,
        output_path=canonical_path,
        dataset_id="ml-prod-candidate-v1",
        git_commit="test",
        created_by="test",
    )
    canonical_path.write_text(json.dumps(canonical), encoding="utf-8")

    report = receipt.build_receipt(
        report_id="test",
        acquisition_receipt=acquisition_receipt,
        production_manifest=production_path,
        canonical_manifest=canonical_path,
    )

    assert report["manifest_publish_complete"] is True
    assert report["blockers"] == []
    assert report["summary"]["external_sample_count"] == 3
    assert report["summary"]["canonical_sample_count"] == 3
    assert report["summary"]["production_manifest_sha256"] == receipt.file_sha256(production_path)
    assert report["summary"]["canonical_dataset_manifest_sha256"] == receipt.file_sha256(canonical_path)
    assert report["configuration"]["production_manifest_sha256"] == receipt.file_sha256(production_path)
    assert report["configuration"]["canonical_dataset_manifest_sha256"] == receipt.file_sha256(canonical_path)
    assert report["source_status_summary"]["manifest_publish_complete"] is True
    assert report["source_status_summary"]["passed_checks"] == report["source_status_summary"]["check_count"]
    assert report["source_status_summary"]["acquisition_transcript_vx_policy_valid"] is True
    assert report["source_status_summary"]["acquisition_receipt_expected_vx_policy_valid"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["summary"]["acquisition_transcript_vx_policy_valid"] is True
    assert report["summary"]["acquisition_transcript_vx_samples_in_training_splits"] is False
    assert report["summary"]["acquisition_receipt_expected_vx_policy_valid"] is True
    assert {check["name"] for check in report["checks"]} >= {
        "acquisition_transcript_vx_policy_valid_for_publish",
        "acquisition_receipt_expected_vx_policy_metadata_only_boundary",
        "production_manifest_sha256_recorded",
        "canonical_dataset_manifest_sha256_recorded",
        "canonical_manifest_raw_samples_not_in_git",
        "canonical_manifest_raw_sample_storage_external",
        "canonical_manifest_storage_refs_match_expected_layout",
    }
    assert report["source_status_summary"]["canonical_manifest_raw_samples_not_in_git"] is True
    assert report["source_status_summary"]["canonical_manifest_raw_sample_storage_external"] is True
    assert report["source_status_summary"]["canonical_manifest_storage_refs_match_expected_layout"] is True


def test_build_receipt_rejects_canonical_label_mismatch(tmp_path: Path) -> None:
    acquisition_receipt = tmp_path / "20260604T-ml-wave1-acquisition-receipt.json"
    production_path = tmp_path / "lab" / "production" / "manifest.json"
    production_path.parent.mkdir(parents=True)
    production = production_manifest()
    production_path.write_text(json.dumps(production), encoding="utf-8")
    canonical_path = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    acquisition_receipt.write_text(
        json.dumps(ready_acquisition_receipt(production_manifest=production_path, canonical_manifest=canonical_path)),
        encoding="utf-8",
    )
    canonical = publisher.build_contract_manifest(
        production,
        source_manifest_path=production_path,
        output_path=canonical_path,
        dataset_id="ml-prod-candidate-v1",
        git_commit="test",
        created_by="test",
    )
    canonical["samples"][0]["label"] = "goodware"
    canonical_path.write_text(json.dumps(canonical), encoding="utf-8")

    report = receipt.build_receipt(
        report_id="test",
        acquisition_receipt=acquisition_receipt,
        production_manifest=production_path,
        canonical_manifest=canonical_path,
    )

    assert report["manifest_publish_complete"] is False
    assert "canonical_manifest_does_not_match_external_labels" in report["blockers"]
    assert report["source_status_summary"]["canonical_sample_count"] == 3
    assert "canonical_manifest_does_not_match_external_labels" in report["source_status_summary"]["blockers"]


def test_build_receipt_rejects_canonical_storage_layout_mismatch(tmp_path: Path) -> None:
    acquisition_receipt = tmp_path / "20260604T-ml-wave1-acquisition-receipt.json"
    production_path = tmp_path / "lab" / "production" / "manifest.json"
    production_path.parent.mkdir(parents=True)
    production = production_manifest()
    production_path.write_text(json.dumps(production), encoding="utf-8")
    canonical_path = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    acquisition_receipt.write_text(
        json.dumps(ready_acquisition_receipt(production_manifest=production_path, canonical_manifest=canonical_path)),
        encoding="utf-8",
    )
    canonical = publisher.build_contract_manifest(
        production,
        source_manifest_path=production_path,
        output_path=canonical_path,
        dataset_id="ml-prod-candidate-v1",
        git_commit="test",
        created_by="test",
    )
    canonical["samples"][0]["storage_ref"] = "external://tamandua-ml-production/other/" + canonical["samples"][0]["sha256"]
    canonical_path.write_text(json.dumps(canonical), encoding="utf-8")

    report = receipt.build_receipt(
        report_id="test",
        acquisition_receipt=acquisition_receipt,
        production_manifest=production_path,
        canonical_manifest=canonical_path,
    )

    assert report["manifest_publish_complete"] is False
    assert "canonical_manifest_storage_refs_layout_mismatch" in report["blockers"]
    assert report["source_status_summary"]["canonical_manifest_storage_refs_external"] is True
    assert report["source_status_summary"]["canonical_manifest_storage_refs_match_expected_layout"] is False


def test_build_receipt_rejects_stale_acquisition_receipt_manifest_refs(tmp_path: Path) -> None:
    acquisition_receipt = tmp_path / "20260604T-ml-wave1-acquisition-receipt.json"
    production_path = tmp_path / "lab" / "production" / "manifest.json"
    production_path.parent.mkdir(parents=True)
    production = production_manifest()
    production_path.write_text(json.dumps(production), encoding="utf-8")
    canonical_path = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    acquisition_receipt.write_text(
        json.dumps(
            ready_acquisition_receipt(
                production_manifest=tmp_path / "other" / "manifest.json",
                canonical_manifest=canonical_path,
            )
        ),
        encoding="utf-8",
    )
    canonical = publisher.build_contract_manifest(
        production,
        source_manifest_path=production_path,
        output_path=canonical_path,
        dataset_id="ml-prod-candidate-v1",
        git_commit="test",
        created_by="test",
    )
    canonical_path.write_text(json.dumps(canonical), encoding="utf-8")

    report = receipt.build_receipt(
        report_id="test",
        acquisition_receipt=acquisition_receipt,
        production_manifest=production_path,
        canonical_manifest=canonical_path,
    )

    assert report["manifest_publish_complete"] is False
    assert "acquisition_receipt_production_manifest_mismatch" in report["blockers"]
