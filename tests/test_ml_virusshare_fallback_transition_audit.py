from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_virusshare_fallback_transition_audit import build_report  # noqa: E402


def _write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_build_report_blocks_until_secret_and_transcript_contract_are_ready(tmp_path: Path) -> None:
    readiness = {
        "source_status_summary": {
            "ready_for_guarded_virusshare_fallback": False,
            "blockers": ["virusshare_api_key_present", "virusshare_api_key_not_placeholder"],
        }
    }
    packet_check = {"source_status_summary": {"passed": True}}
    fallback_packet = {
        "operator_commands": {
            "execute_command": (
                "python apps\\tamandua_ml\\scripts\\download_production_dataset.py "
                "--output $env:TAMANDUA_ML_DATA_ROOT\\production --samples-per-class 10000 "
                "--skip-vt-validation --vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json "
                "--use-virusshare-fallback --virusshare-archive-range 00400 00410 "
                "--virusshare-count-per-archive 1000 --resume --yes"
            )
        },
        "execution_policy": {
            "requires_vx_download_guard_unset": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "virusshare_archive_range": ["00400", "00410"],
            "virusshare_count_per_archive": 1000,
        },
    }
    canonical_packet = {"operator_commands": {"acquisition_command": "python apps\\tamandua_ml\\scripts\\download_production_dataset.py --output $env:TAMANDUA_ML_DATA_ROOT\\production --samples-per-class 10000 --skip-vt-validation --vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json --resume --yes"}}

    report = build_report(
        readiness_path=_write(tmp_path / "readiness.json", readiness),
        packet_check_path=_write(tmp_path / "packet-check.json", packet_check),
        fallback_packet_path=_write(tmp_path / "fallback-packet.json", fallback_packet),
        canonical_guarded_packet_path=_write(tmp_path / "canonical-packet.json", canonical_packet),
        report_id="test",
    )

    assert report["source_status_summary"]["ready_for_secret_gated_fallback_execution"] is False
    assert report["source_status_summary"]["ready_for_manifest_publish_after_fallback"] is False
    assert report["source_status_summary"]["transcript_contract_ready_for_fallback"] is True
    assert "virusshare_api_key_present" in report["source_status_summary"]["transition_blockers"]
    assert "virusshare_api_key_not_placeholder" in report["source_status_summary"]["transition_blockers"]
    assert "missing_real_fallback_transcript_and_refreshed_receipts" in report["source_status_summary"]["transition_blockers"]


def test_build_report_keeps_manifest_publish_blocked_after_secret_ready(tmp_path: Path) -> None:
    readiness = {"source_status_summary": {"ready_for_guarded_virusshare_fallback": True, "blockers": []}}
    packet_check = {"source_status_summary": {"passed": True}}
    command = "python apps\\tamandua_ml\\scripts\\download_production_dataset.py --output $env:TAMANDUA_ML_DATA_ROOT\\production --samples-per-class 10000 --skip-vt-validation --vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json --use-virusshare-fallback --virusshare-archive-range 00400 00410 --virusshare-count-per-archive 1000 --resume --yes"
    fallback_packet = {
        "operator_commands": {"execute_command": command},
        "execution_policy": {
            "requires_vx_download_guard_unset": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "virusshare_archive_range": ["00400", "00410"],
            "virusshare_count_per_archive": 1000,
        },
    }
    canonical_packet = {"operator_commands": {"acquisition_command": "different-command"}}

    report = build_report(
        readiness_path=_write(tmp_path / "readiness.json", readiness),
        packet_check_path=_write(tmp_path / "packet-check.json", packet_check),
        fallback_packet_path=_write(tmp_path / "fallback-packet.json", fallback_packet),
        canonical_guarded_packet_path=_write(tmp_path / "canonical-packet.json", canonical_packet),
        report_id="test",
    )

    assert report["source_status_summary"]["ready_for_secret_gated_fallback_execution"] is True
    assert report["source_status_summary"]["ready_for_manifest_publish_after_fallback"] is False
    assert report["source_status_summary"]["transcript_contract_ready_for_fallback"] is True
    assert report["source_status_summary"]["transition_blockers"] == [
        "missing_real_fallback_transcript_and_refreshed_receipts"
    ]
