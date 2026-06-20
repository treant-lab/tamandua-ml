from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_wave1_source_decision import build_report  # noqa: E402


def _write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _vx_inventory() -> dict:
    return {
        "metadata": {
            "inventory_role": "holdout_candidate",
            "archive_downloaded": False,
            "archive_extraction_performed": False,
            "used_in_training": False,
        }
    }


def test_build_report_selects_virusshare_when_malwarebazaar_is_403_and_secret_missing(tmp_path: Path) -> None:
    malwarebazaar = {
        "source_status_summary": {
            "ready_for_wave1_network_retry": False,
            "metadata_api_status_code": 403,
            "metadata_query_status": "",
            "sample_metadata_count": 0,
        }
    }
    virusshare = {
        "source_status_summary": {
            "ready_for_guarded_virusshare_fallback": False,
            "blockers": ["virusshare_api_key_present", "virusshare_api_key_not_placeholder"],
            "virusshare_hashlist_ready": True,
        }
    }
    packet = {"operator_commands": {"execute_command": "python download_production_dataset.py --use-virusshare-fallback"}}

    report = build_report(
        malwarebazaar_probe_path=_write(tmp_path / "mb.json", malwarebazaar),
        virusshare_readiness_path=_write(tmp_path / "vs.json", virusshare),
        virusshare_packet_path=_write(tmp_path / "packet.json", packet),
        vx_inventory_path=_write(tmp_path / "vx.json", _vx_inventory()),
        report_id="test",
    )

    summary = report["source_status_summary"]
    assert summary["passed"] is True
    assert summary["decision_status"] == "waiting_for_usable_virusshare_secret"
    assert summary["selected_route"] == "virusshare_fallback"
    assert summary["malwarebazaar_ready"] is False
    assert summary["virusshare_waiting_only_for_secret"] is True
    assert summary["vx_allowed_for_training"] is False
    assert "malwarebazaar_metadata_probe_not_ready" in summary["blockers"]
    assert "virusshare_api_key_present" in summary["blockers"]
    assert "virusshare_api_key_not_placeholder" in summary["blockers"]
    assert report["source_options"][2]["status"] == "holdout_only"


def test_build_report_prefers_malwarebazaar_when_metadata_probe_is_ready(tmp_path: Path) -> None:
    malwarebazaar = {
        "source_status_summary": {
            "ready_for_wave1_network_retry": True,
            "metadata_api_status_code": 200,
            "metadata_query_status": "ok",
            "sample_metadata_count": 100,
        }
    }
    virusshare = {
        "source_status_summary": {
            "ready_for_guarded_virusshare_fallback": True,
            "blockers": [],
            "virusshare_hashlist_ready": True,
        }
    }

    report = build_report(
        malwarebazaar_probe_path=_write(tmp_path / "mb.json", malwarebazaar),
        virusshare_readiness_path=_write(tmp_path / "vs.json", virusshare),
        virusshare_packet_path=_write(tmp_path / "packet.json", {"operator_commands": {}}),
        vx_inventory_path=_write(tmp_path / "vx.json", _vx_inventory()),
        report_id="test",
    )

    summary = report["source_status_summary"]
    assert summary["decision_status"] == "ready_for_guarded_malwarebazaar_retry"
    assert summary["selected_route"] == "malwarebazaar_primary"
    assert summary["malwarebazaar_ready"] is True
    assert summary["virusshare_ready"] is True
    assert summary["blockers"] == []


def test_build_report_flags_unexpected_vx_training_state(tmp_path: Path) -> None:
    vx_inventory = {
        "metadata": {
            "inventory_role": "holdout_candidate",
            "archive_downloaded": True,
            "archive_extraction_performed": True,
            "used_in_training": True,
        }
    }

    report = build_report(
        malwarebazaar_probe_path=_write(tmp_path / "mb.json", {"source_status_summary": {}}),
        virusshare_readiness_path=_write(tmp_path / "vs.json", {"source_status_summary": {"blockers": []}}),
        virusshare_packet_path=_write(tmp_path / "packet.json", {"operator_commands": {}}),
        vx_inventory_path=_write(tmp_path / "vx.json", vx_inventory),
        report_id="test",
    )

    assert report["source_status_summary"]["vx_allowed_for_training"] is True
    assert "vx_unexpectedly_allowed_for_training" in report["source_status_summary"]["blockers"]
