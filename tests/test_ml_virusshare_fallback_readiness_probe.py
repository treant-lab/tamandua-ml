from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_virusshare_fallback_readiness_probe import build_report  # noqa: E402


def write_inputs(tmp_path: Path, data_root: Path) -> tuple[Path, Path]:
    dry_run = tmp_path / "virusshare-dry-run.json"
    hashlist_probe = tmp_path / "virusshare-hashlist-probe.json"
    dry_run.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-production-acquisition-dry-run/v1",
                "kind": "MLProductionAcquisitionDryRun",
                "configuration": {
                    "output_dir": str(data_root / "production"),
                    "use_virusshare_fallback": True,
                    "virusshare_archive_range": ["00400", "00410"],
                },
                "planned_phases": [
                    {
                        "name": "virusshare_fallback_acquisition",
                        "enabled": True,
                        "executed_in_dry_run": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    hashlist_probe.write_text(
        json.dumps(
            {
                "source_status_summary": {
                    "ready_for_wave1_virusshare_hashlist": True,
                    "metadata_api_status_code": 200,
                    "hash_count": 65536,
                    "downloads_samples": False,
                    "uses_file_download_api": False,
                }
            }
        ),
        encoding="utf-8",
    )
    return dry_run, hashlist_probe


def test_build_report_ready_when_inputs_and_secret_are_present(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "external-data"
    dry_run, hashlist_probe = write_inputs(tmp_path, data_root)
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "vs_live_test_secret")
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_METADATA_PROBE", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        hashlist_probe_path=hashlist_probe,
        real_acquisition_transcript_path=tmp_path / "absent-transcript.json",
        canonical_dataset_manifest_path=tmp_path / "absent-manifest.json",
        min_free_gib=0,
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["ready_for_guarded_virusshare_fallback"] is True
    assert report["source_status_summary"]["virusshare_api_key_present"] is True
    assert report["source_status_summary"]["virusshare_api_key_not_placeholder"] is True
    assert report["source_status_summary"]["all_guards_absent"] is True


def test_build_report_blocks_without_virusshare_api_key(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "external-data"
    dry_run, hashlist_probe = write_inputs(tmp_path, data_root)
    monkeypatch.delenv("VIRUSSHARE_API_KEY", raising=False)

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        hashlist_probe_path=hashlist_probe,
        real_acquisition_transcript_path=tmp_path / "absent-transcript.json",
        canonical_dataset_manifest_path=tmp_path / "absent-manifest.json",
        min_free_gib=0,
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "virusshare_api_key_present" in report["source_status_summary"]["blockers"]
    assert "virusshare_api_key_not_placeholder" in report["source_status_summary"]["blockers"]


def test_build_report_blocks_placeholder_virusshare_api_key(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "external-data"
    dry_run, hashlist_probe = write_inputs(tmp_path, data_root)
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "<from isolated lab secret store>")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        hashlist_probe_path=hashlist_probe,
        real_acquisition_transcript_path=tmp_path / "absent-transcript.json",
        canonical_dataset_manifest_path=tmp_path / "absent-manifest.json",
        min_free_gib=0,
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert report["source_status_summary"]["virusshare_api_key_present"] is True
    assert report["source_status_summary"]["virusshare_api_key_not_placeholder"] is False
    assert "virusshare_api_key_not_placeholder" in report["source_status_summary"]["blockers"]
    assert all("<from isolated lab secret store>" not in check["detail"] for check in report["checks"])


def test_build_report_blocks_when_hashlist_probe_is_not_ready(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "external-data"
    dry_run, hashlist_probe = write_inputs(tmp_path, data_root)
    hashlist_probe.write_text(json.dumps({"source_status_summary": {"ready_for_wave1_virusshare_hashlist": False}}), encoding="utf-8")
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "vs_live_test_secret")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        hashlist_probe_path=hashlist_probe,
        real_acquisition_transcript_path=tmp_path / "absent-transcript.json",
        canonical_dataset_manifest_path=tmp_path / "absent-manifest.json",
        min_free_gib=0,
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "virusshare_hashlist_ready" in report["source_status_summary"]["blockers"]


def test_build_report_allows_failed_prior_transcript_to_be_superseded(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "external-data"
    dry_run, hashlist_probe = write_inputs(tmp_path, data_root)
    failed_transcript = tmp_path / "failed-transcript.json"
    failed_transcript.write_text(json.dumps({"returncode": 1}), encoding="utf-8")
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "vs_live_test_secret")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        hashlist_probe_path=hashlist_probe,
        real_acquisition_transcript_path=failed_transcript,
        canonical_dataset_manifest_path=tmp_path / "absent-manifest.json",
        min_free_gib=0,
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["prior_transcript_returncode"] == 1
    assert "real_acquisition_transcript_clear_for_retry" not in report["source_status_summary"]["blockers"]


def test_build_report_blocks_successful_prior_transcript(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "external-data"
    dry_run, hashlist_probe = write_inputs(tmp_path, data_root)
    successful_transcript = tmp_path / "successful-transcript.json"
    successful_transcript.write_text(json.dumps({"returncode": 0}), encoding="utf-8")
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "vs_live_test_secret")

    report = build_report(
        data_root=data_root,
        dry_run_path=dry_run,
        hashlist_probe_path=hashlist_probe,
        real_acquisition_transcript_path=successful_transcript,
        canonical_dataset_manifest_path=tmp_path / "absent-manifest.json",
        min_free_gib=0,
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "real_acquisition_transcript_clear_for_retry" in report["source_status_summary"]["blockers"]
