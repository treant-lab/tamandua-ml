from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_acquisition_readiness_probe import build_report


def valid_vx_inventory() -> dict:
    return {
        "api_version": "tamandua.io/ml-vx-underground-inventory/v1",
        "kind": "VxUndergroundInTheWildInventory",
        "metadata": {
            "created_at": "2026-06-04T19:02:00Z",
            "listing_url": "https://vx-underground.org/Samples/InTheWild%20Collection/Downloadable%20Releases",
            "collection_method": "browser_observed_after_script_fetch_403",
            "script_fetch_status": "blocked_http_403",
            "archive_downloaded": False,
            "inventory_role": "holdout_candidate",
            "used_in_training": False,
            "raw_archives_in_repo": False,
            "archive_extraction_performed": False,
            "endpoint_exposed": False,
            "claim_boundary": (
                "Inventory metadata only. It does not download, extract, execute, classify, "
                "or train on malware samples."
            ),
        },
        "archives": [
            {
                "release_id": "0161",
                "filename": "InTheWild.0161.7z",
                "url": "",
                "listed_size": "33,461.54 MB",
                "listed_modified": "2025/04/23",
                "source": "vx-underground-inthewild-browser-observed",
            }
        ],
    }


def write_inputs(tmp_path: Path, data_root: Path) -> tuple[Path, Path, Path]:
    dry_run = tmp_path / "dry-run.json"
    vx_inventory = tmp_path / "vx.json"
    status = tmp_path / "status.json"
    dry_run.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-production-acquisition-dry-run/v1",
                "kind": "MLProductionAcquisitionDryRun",
                "configuration": {
                    "output_dir": str(data_root / "production"),
                    "vx_inventory": str(vx_inventory),
                },
                "vx_policy": {
                    "vx_inventory_ref": str(vx_inventory),
                    "vx_inventory_metadata_only": True,
                    "vx_samples_in_training_splits": False,
                    "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                    "vx_archive_download_guard_must_be_unset": True,
                    "operator_note": (
                        "Wave 1 dry-run may validate VX inventory metadata as holdout_candidate context only. "
                        "VX archive downloads require a separate approved run and must not be enabled here."
                    ),
                },
                "safety_gates": {"downloads_raw_malware": False},
            }
        ),
        encoding="utf-8",
    )
    vx_inventory.write_text(json.dumps(valid_vx_inventory()), encoding="utf-8")
    status.write_text(
        json.dumps({"next_actions": [{"package_id": "ml_data_governed_acquisition"}]}),
        encoding="utf-8",
    )
    return dry_run, vx_inventory, status


def test_acquisition_readiness_passes_for_external_data_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH", raising=False)
    monkeypatch.setenv("TAMANDUA_MALWAREBAZAAR_AUTH_KEY", "test-redacted")
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        real_acquisition_transcript_path=tmp_path / "absent-real-acquisition-transcript.json",
        canonical_dataset_manifest_path=tmp_path / "absent-canonical-dataset-manifest.json",
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is True
    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source_status_summary"]["status_next_action_is_acquisition"] is True
    assert report["source_status_summary"]["acquisition_guard_absent_before_real_run"] is True
    assert report["source_status_summary"]["manifest_publish_guard_absent_before_real_run"] is True
    assert report["source_status_summary"]["malware_bazaar_auth_key_env"] == "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
    assert report["source_status_summary"]["malware_bazaar_auth_key_present"] is True
    assert report["source_status_summary"]["dry_run_vx_policy_metadata_only_boundary"] is True
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_must_be_unset"] is True
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["source_status_summary"]["real_acquisition_transcript_absent_before_real_run"] is True
    assert report["source_status_summary"]["canonical_dataset_manifest_absent_before_real_run"] is True
    assert next(check for check in report["checks"] if check["name"] == "production_dir_writeable")["passed"] is True


def test_acquisition_readiness_rejects_missing_malware_bazaar_auth_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("TAMANDUA_MALWAREBAZAAR_AUTH_KEY", raising=False)
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["malware_bazaar_auth_key_present"] is False
    auth_check = next(check for check in report["checks"] if check["name"] == "malware_bazaar_auth_key_present")
    assert auth_check["passed"] is False


def test_acquisition_readiness_rejects_repo_data_root(tmp_path: Path) -> None:
    data_root = ROOT / "apps" / "tamandua_ml" / "data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["passed"] is False
    assert report["source_status_summary"]["data_root_outside_repo"] is False
    assert next(check for check in report["checks"] if check["name"] == "data_root_outside_repo")["passed"] is False


def test_acquisition_readiness_rejects_wrong_next_action(tmp_path: Path) -> None:
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)
    status.write_text(json.dumps({"next_actions": [{"package_id": "ml1_train_candidate_and_model_card"}]}), encoding="utf-8")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["passed"] is False
    assert report["source_status_summary"]["status_next_action_is_acquisition"] is False
    assert next(check for check in report["checks"] if check["name"] == "status_next_action_is_acquisition")["passed"] is False


def test_acquisition_readiness_rejects_vx_inventory_download_claim(tmp_path: Path) -> None:
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)
    payload = valid_vx_inventory()
    payload["metadata"]["archive_downloaded"] = True
    vx_inventory.write_text(json.dumps(payload), encoding="utf-8")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["passed"] is False
    assert report["source_status_summary"]["vx_inventory_contract_shape_valid"] is False
    vx_check = next(check for check in report["checks"] if check["name"] == "vx_inventory_contract_shape_valid")
    assert vx_check["passed"] is False
    assert "archive_downloaded" in vx_check["detail"]


def test_acquisition_readiness_rejects_enabled_real_acquisition_guard(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", "1")
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["acquisition_guard_absent_before_real_run"] is False
    guard_check = next(check for check in report["checks"] if check["name"] == "acquisition_guard_absent_before_real_run")
    assert guard_check["passed"] is False


def test_acquisition_readiness_rejects_existing_real_artifacts(tmp_path: Path) -> None:
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)
    transcript = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json"
    canonical_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    transcript.write_text("{}", encoding="utf-8")
    canonical_manifest.write_text("{}", encoding="utf-8")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        real_acquisition_transcript_path=transcript,
        canonical_dataset_manifest_path=canonical_manifest,
        min_free_gib=0,
        report_id="test_readiness",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["real_acquisition_transcript_absent_before_real_run"] is False
    assert report["source_status_summary"]["canonical_dataset_manifest_absent_before_real_run"] is False


def test_acquisition_readiness_allows_retry_after_invalid_transcript_without_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("TAMANDUA_MALWAREBAZAAR_AUTH_KEY", "test-redacted")
    data_root = tmp_path / "external-data"
    dry_run, vx_inventory, status = write_inputs(tmp_path, data_root)
    transcript = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json"
    transcript.write_text('{"returncode": 1}', encoding="utf-8")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        vx_inventory_path=vx_inventory,
        status_path=status,
        real_acquisition_transcript_path=transcript,
        canonical_dataset_manifest_path=tmp_path / "absent-canonical-dataset-manifest.json",
        min_free_gib=0,
        report_id="test_readiness",
    )

    transcript_check = next(
        check for check in report["checks"] if check["name"] == "real_acquisition_transcript_absent_before_real_run"
    )
    assert report["passed"] is True
    assert report["source_status_summary"]["real_acquisition_transcript_absent_before_real_run"] is True
    assert transcript_check["present"] is True
    assert transcript_check["contract_valid"] is False
    assert transcript_check["retry_clear"] is True
