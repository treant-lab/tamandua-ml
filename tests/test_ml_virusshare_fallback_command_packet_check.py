from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_virusshare_fallback_command_packet_check import build_report  # noqa: E402


def _write_json(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _fixtures() -> tuple[dict, dict, dict, dict]:
    readiness = {
        "source_status_summary": {
            "ready_for_guarded_virusshare_fallback": False,
            "passed_checks": 16,
            "failed_checks": 2,
            "blockers": ["virusshare_api_key_present", "virusshare_api_key_not_placeholder"],
            "prior_transcript_returncode": 1,
            "virusshare_hashlist_ready": True,
        }
    }
    dry_run = {
        "configuration": {
            "use_virusshare_fallback": True,
            "virusshare_archive_range": ["00400", "00410"],
        }
    }
    hashlist = {
        "source_status_summary": {
            "hash_count": 65536,
            "downloads_samples": False,
            "uses_file_download_api": False,
        }
    }
    packet = {
        "api_version": "tamandua.io/ml-virusshare-fallback-command-packet/v1",
        "kind": "MLVirusShareFallbackCommandPacket",
        "metadata": {
            "claim_boundary": (
                "No-execution command packet only. It does not set guards, "
                "download malware, or contact live services."
            )
        },
        "readiness_snapshot": {
            "ready_for_guarded_virusshare_fallback": False,
            "passed_checks": 16,
            "failed_checks": 2,
            "blockers": ["virusshare_api_key_present", "virusshare_api_key_not_placeholder"],
            "prior_transcript_returncode": 1,
            "virusshare_hashlist_ready": True,
            "virusshare_hash_count": 65536,
        },
        "operator_commands": {
            "virusshare_key_set_command": "$env:VIRUSSHARE_API_KEY = '<from isolated lab secret store>'",
            "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
            "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
            "vx_guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD -ErrorAction SilentlyContinue",
            "metadata_guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_METADATA_PROBE -ErrorAction SilentlyContinue",
            "readiness_command": (
                "python apps\\tamandua_ml\\scripts\\ml_virusshare_fallback_readiness_probe.py "
                "--data-root D:\\treant\\tamandua_ml_lab"
            ),
            "execute_command": (
                "python apps\\tamandua_ml\\scripts\\download_production_dataset.py "
                "--output $env:TAMANDUA_ML_DATA_ROOT\\production --samples-per-class 10000 "
                "--skip-vt-validation --vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json "
                "--use-virusshare-fallback --virusshare-archive-range 00400 00410 "
                "--virusshare-count-per-archive 1000 --resume --yes"
            ),
            "virusshare_key_cleanup_command": "Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue",
        },
        "execution_policy": {
            "requires_isolated_lab": True,
            "requires_virusshare_api_key": True,
            "requires_real_acquisition_guard": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "requires_data_root_outside_repo": True,
            "requires_vx_download_guard_unset": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "requires_metadata_probe_guard_unset": "TAMANDUA_ALLOW_ML_METADATA_PROBE",
            "raw_malware_must_remain_outside_git": True,
            "expected_samples_per_class": 10000,
            "virusshare_archive_range": ["00400", "00410"],
            "virusshare_count_per_archive": 1000,
        },
        "next_step": {
            "status": "waiting_for_secret",
            "missing": "VIRUSSHARE_API_KEY",
        },
    }
    return packet, readiness, dry_run, hashlist


def test_build_report_passes_for_consistent_packet(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", packet),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["packet_consistent_for_secret_injection"] is True


def test_build_report_fails_when_readiness_snapshot_drifts(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    drifted = copy.deepcopy(packet)
    drifted["readiness_snapshot"]["passed_checks"] = 17

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", drifted),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "readiness_snapshot_matches_or_secret_transition" in report["source_status_summary"]["blockers"]


def test_build_report_fails_when_virusshare_capacity_cannot_cover_target(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    under_capacity = copy.deepcopy(packet)
    under_capacity["operator_commands"]["execute_command"] = under_capacity["operator_commands"]["execute_command"].replace(
        "--virusshare-count-per-archive 1000",
        "--virusshare-count-per-archive 500",
    )
    under_capacity["execution_policy"]["virusshare_count_per_archive"] = 500

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", under_capacity),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "virusshare_capacity_covers_target" in report["source_status_summary"]["blockers"]


def test_build_report_accepts_post_secret_readiness_transition(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    readiness = copy.deepcopy(readiness)
    readiness["source_status_summary"].update(
        {
            "ready_for_guarded_virusshare_fallback": True,
            "passed_checks": 17,
            "failed_checks": 0,
            "blockers": [],
        }
    )

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", packet),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["packet_consistent_for_secret_injection"] is True
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["readiness_snapshot_matches_or_secret_transition"]["passed"] is True
    assert checks["secret_transition_policy_valid"]["passed"] is True


def test_build_report_fails_when_real_secret_is_embedded(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    leaked = copy.deepcopy(packet)
    fake_secret = "abc123" + "SECRET456"
    leaked["operator_commands"]["virusshare_key_set_command"] = f"$env:VIRUSSHARE_API_KEY = '{fake_secret}'"

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", leaked),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "secret_is_placeholder_only" in report["source_status_summary"]["blockers"]


def test_build_report_fails_when_secret_cleanup_is_missing(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    missing_cleanup = copy.deepcopy(packet)
    missing_cleanup["operator_commands"]["virusshare_key_cleanup_command"] = ""

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", missing_cleanup),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "secret_lifecycle_policy_is_explicit" in report["source_status_summary"]["blockers"]


def test_build_report_fails_when_execute_command_embeds_api_key_argument(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    leaked_command = copy.deepcopy(packet)
    leaked_command["operator_commands"]["execute_command"] += " --api-key SHOULD_NOT_BE_HERE"

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", leaked_command),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "secret_lifecycle_policy_is_explicit" in report["source_status_summary"]["blockers"]


def test_build_report_fails_when_guard_cleanup_is_incomplete(tmp_path: Path) -> None:
    packet, readiness, dry_run, hashlist = _fixtures()
    missing_guard_cleanup = copy.deepcopy(packet)
    missing_guard_cleanup["operator_commands"]["metadata_guard_cleanup_command"] = ""

    report = build_report(
        packet_path=_write_json(tmp_path / "packet.json", missing_guard_cleanup),
        readiness_path=_write_json(tmp_path / "readiness.json", readiness),
        dry_run_path=_write_json(tmp_path / "dry-run.json", dry_run),
        hashlist_probe_path=_write_json(tmp_path / "hashlist.json", hashlist),
        report_id="test",
    )

    assert report["source_status_summary"]["passed"] is False
    assert "guard_policy_is_explicit" in report["source_status_summary"]["blockers"]
