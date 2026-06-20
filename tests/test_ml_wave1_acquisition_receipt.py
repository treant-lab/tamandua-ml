import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_acquisition_receipt as receipt  # noqa: E402


def test_build_receipt_blocks_when_external_manifest_is_absent() -> None:
    packet = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-wave1-execution-packet.json"
    readiness = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-acquisition-readiness.json"
    intake = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-wave1-lab-run-intake.json"

    report = receipt.build_receipt(
        report_id="test",
        execution_packet_path=packet,
        acquisition_readiness_path=readiness,
        lab_run_intake_path=intake,
        acquisition_transcript_path=ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-wave1-real-acquisition-transcript.json",
    )

    assert report["ready_for_manifest_publish"] is False
    assert "acquisition_readiness_not_passed" in report["blockers"]
    assert "lab_run_intake_not_ready_for_post_acquisition_refresh" in report["blockers"]
    assert "wave1_acquisition_transcript_invalid" in report["blockers"]
    assert "missing_external_production_manifest" in report["blockers"]
    assert report["source"]["wave1_lab_run_intake"].endswith("20260604T-ml-wave1-lab-run-intake.json")
    assert report["source"]["wave1_acquisition_transcript"].endswith("20260604T-ml-wave1-real-acquisition-transcript.json")
    assert any(check["name"] == "lab_run_intake_ready_for_post_acquisition_refresh" for check in report["checks"])
    assert any(check["name"] == "acquisition_transcript_present" for check in report["checks"])
    assert "wave_1_manifest_publish_launcher.ps1" in report["configuration"]["publish_command"]
    assert "publish_dataset_manifest.py" not in report["configuration"]["publish_command"]
    assert report["source_status_summary"]["ready_for_manifest_publish"] is False
    assert report["source_status_summary"]["lab_run_intake_ready_for_post_acquisition_refresh"] is False
    assert report["source_status_summary"]["acquisition_transcript_present"] is True
    assert report["source_status_summary"]["acquisition_transcript_valid"] is False
    assert report["source_status_summary"]["acquisition_transcript_validation"] == "failed"
    assert report["source_status_summary"]["acquisition_transcript_vx_policy_valid"] is False
    assert report["source_status_summary"]["acquisition_transcript_vx_samples_in_training_splits"] is None
    assert any(check["name"] == "acquisition_transcript_vx_policy_valid" for check in report["checks"])
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_must_be_unset"] is True
    assert report["source_status_summary"]["expected_vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["expected_vx_samples_in_training_splits"] is False
    assert any(check["name"] == "expected_vx_policy_metadata_only_boundary" and check["passed"] is True for check in report["checks"])
    assert report["source_status_summary"]["production_manifest_exists"] is False
    assert report["source_status_summary"]["sample_count"] == 0
    assert report["source_status_summary"]["check_count"] == 12
    assert report["source_status_summary"]["failed_checks"] == 7
    assert report["source_status_summary"]["blocker_count"] == 4


def test_validate_external_manifest_shape_accepts_required_splits() -> None:
    manifest = {
        "splits": {
            "train": [{"sha256": "a" * 64, "label": "malware"}, {"sha256": "b" * 64, "label": "goodware"}],
            "val": [{"sha256": "c" * 64, "label": "malware"}, {"sha256": "d" * 64, "label": "goodware"}],
            "test": [{"sha256": "e" * 64, "label": "malware"}, {"sha256": "f" * 64, "label": "goodware"}],
        }
    }

    ok, blockers, counts = receipt.validate_external_manifest_shape(manifest)

    assert ok is True
    assert blockers == []
    assert counts["train"] == 2


def test_validate_external_manifest_shape_accepts_validation_split_alias() -> None:
    manifest = {
        "splits": {
            "train": [{"sha256": "a" * 64, "label": "malware"}, {"sha256": "b" * 64, "label": "goodware"}],
            "validation": [{"sha256": "c" * 64, "label": "malware"}, {"sha256": "d" * 64, "label": "goodware"}],
            "test": [{"sha256": "e" * 64, "label": "malware"}, {"sha256": "f" * 64, "label": "goodware"}],
        }
    }

    ok, blockers, counts = receipt.validate_external_manifest_shape(manifest)

    assert ok is True
    assert blockers == []
    assert counts["val"] == 2


def test_validate_external_manifest_shape_rejects_missing_goodware() -> None:
    manifest = {
        "splits": {
            "train": [{"sha256": "a" * 64, "label": "malware"}],
            "val": [{"sha256": "b" * 64, "label": "malware"}],
            "test": [{"sha256": "c" * 64, "label": "malware"}],
        }
    }

    ok, blockers, _ = receipt.validate_external_manifest_shape(manifest)

    assert ok is False
    assert "production_manifest_missing_goodware_label" in blockers


def test_validate_external_manifest_shape_rejects_unresolved_training_label() -> None:
    manifest = {
        "splits": {
            "train": [{"sha256": "a" * 64, "label": "malware"}, {"sha256": "b" * 64, "label": "goodware"}],
            "val": [{"sha256": "c" * 64, "label": "malware"}, {"sha256": "d" * 64, "label": "goodware"}],
            "test": [{"sha256": "e" * 64, "label": "unknown"}, {"sha256": "f" * 64, "label": "goodware"}],
        }
    }

    ok, blockers, _ = receipt.validate_external_manifest_shape(manifest)

    assert ok is False
    assert "production_manifest_unresolved_label:test[0]" in blockers


def test_validate_external_manifest_shape_rejects_duplicate_hash_across_splits() -> None:
    manifest = {
        "splits": {
            "train": [{"sha256": "a" * 64, "label": "malware"}, {"sha256": "b" * 64, "label": "goodware"}],
            "val": [{"sha256": "a" * 64, "label": "malware"}, {"sha256": "c" * 64, "label": "goodware"}],
            "test": [{"sha256": "d" * 64, "label": "malware"}, {"sha256": "e" * 64, "label": "goodware"}],
        }
    }

    ok, blockers, _ = receipt.validate_external_manifest_shape(manifest)

    assert ok is False
    assert any(blocker.startswith("duplicate_sha256:val[0]") for blocker in blockers)


def test_validate_external_manifest_shape_rejects_non_hex_sha256() -> None:
    manifest = {
        "splits": {
            "train": [{"sha256": "z" * 64, "label": "malware"}, {"sha256": "b" * 64, "label": "goodware"}],
            "val": [{"sha256": "c" * 64, "label": "malware"}, {"sha256": "d" * 64, "label": "goodware"}],
            "test": [{"sha256": "e" * 64, "label": "malware"}, {"sha256": "f" * 64, "label": "goodware"}],
        }
    }

    ok, blockers, _ = receipt.validate_external_manifest_shape(manifest)

    assert ok is False
    assert "invalid_sha256:train[0]" in blockers


def test_validate_external_manifest_shape_rejects_vx_training_source() -> None:
    manifest = {
        "splits": {
            "train": [
                {"sha256": "a" * 64, "label": "malware", "source": "vx-underground-inthewild"},
                {"sha256": "b" * 64, "label": "goodware"},
            ],
            "val": [{"sha256": "c" * 64, "label": "malware"}, {"sha256": "d" * 64, "label": "goodware"}],
            "test": [{"sha256": "e" * 64, "label": "malware"}, {"sha256": "f" * 64, "label": "goodware"}],
        }
    }

    ok, blockers, _ = receipt.validate_external_manifest_shape(manifest)

    assert ok is False
    assert "production_manifest_training_split_uses_vx_source:train[0]" in blockers
