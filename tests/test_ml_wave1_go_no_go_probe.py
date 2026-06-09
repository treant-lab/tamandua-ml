from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_go_no_go_probe as probe_module
from ml_wave1_go_no_go_probe import build_report


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_wave1_go_no_go_reports_go_when_prereqs_are_green(tmp_path: Path, monkeypatch) -> None:
    def always_valid(_data: dict, _path: Path) -> None:
        return None

    monkeypatch.setattr(probe_module, "validate_acquisition_readiness", always_valid)
    monkeypatch.setattr(probe_module, "validate_acquisition_dry_run", always_valid)
    monkeypatch.setattr(probe_module, "validate_manifest_publish_transition", always_valid)
    monkeypatch.setattr(probe_module, "validate_dataset_manifest_publish_probe", always_valid)
    monkeypatch.setattr(probe_module, "validate_execution_status", always_valid)

    handoff = tmp_path / "handoff"
    (handoff / "wave_1_real_acquisition_launcher.ps1").parent.mkdir(parents=True)
    (handoff / "wave_1_real_acquisition_launcher.ps1").write_text("Write-Host ok\n", encoding="utf-8")
    status = write_json(
        tmp_path / "status.json",
        {
            "next_actions": [
                {
                    "action_type": "launch_package",
                    "package_id": "ml_data_governed_acquisition",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                }
            ]
        },
    )

    report = build_report(
        report_id="test_go",
        readiness_path=write_json(tmp_path / "readiness.json", {}),
        dry_run_path=write_json(tmp_path / "dry-run.json", {}),
        status_path=status,
        transition_path=write_json(tmp_path / "transition.json", {}),
        publish_probe_path=write_json(tmp_path / "publish-probe.json", {}),
        handoff_dir=handoff,
        canonical_manifest=tmp_path / "missing-canonical.json",
    )

    assert report["go_for_guarded_real_acquisition"] is True
    assert report["ml1_blocked_until_canonical_manifest"] is True
    assert report["source_status_summary"]["go_for_guarded_real_acquisition"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source_status_summary"]["next_action_is_guarded_acquisition"] is True
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_download_authorized_by_go_no_go"] is False
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    assert next(check for check in report["checks"] if check["name"] == "vx_policy_metadata_only_boundary")["passed"] is True
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in report["next_operator_action"]
    assert "acquisition receipt" in report["next_operator_action"]
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in report["next_operator_action"]
    assert "metadata-only" in report["next_operator_action"]


def test_wave1_go_no_go_rejects_existing_canonical_manifest(tmp_path: Path, monkeypatch) -> None:
    def always_valid(_data: dict, _path: Path) -> None:
        return None

    monkeypatch.setattr(probe_module, "validate_acquisition_readiness", always_valid)
    monkeypatch.setattr(probe_module, "validate_acquisition_dry_run", always_valid)
    monkeypatch.setattr(probe_module, "validate_manifest_publish_transition", always_valid)
    monkeypatch.setattr(probe_module, "validate_dataset_manifest_publish_probe", always_valid)
    monkeypatch.setattr(probe_module, "validate_execution_status", always_valid)

    handoff = tmp_path / "handoff"
    (handoff / "wave_1_real_acquisition_launcher.ps1").parent.mkdir(parents=True)
    (handoff / "wave_1_real_acquisition_launcher.ps1").write_text("Write-Host ok\n", encoding="utf-8")
    canonical = write_json(tmp_path / "canonical.json", {})
    status = write_json(
        tmp_path / "status.json",
        {
            "next_actions": [
                {
                    "action_type": "launch_package",
                    "package_id": "ml_data_governed_acquisition",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                }
            ]
        },
    )

    report = build_report(
        report_id="test_no_go",
        readiness_path=write_json(tmp_path / "readiness.json", {}),
        dry_run_path=write_json(tmp_path / "dry-run.json", {}),
        status_path=status,
        transition_path=write_json(tmp_path / "transition.json", {}),
        publish_probe_path=write_json(tmp_path / "publish-probe.json", {}),
        handoff_dir=handoff,
        canonical_manifest=canonical,
    )

    assert report["go_for_guarded_real_acquisition"] is False
    assert report["source_status_summary"]["go_for_guarded_real_acquisition"] is False
    assert report["source_status_summary"]["canonical_dataset_manifest_absent"] is False
    assert report["vx_policy"]["vx_download_authorized_by_go_no_go"] is False
    assert next(check for check in report["checks"] if check["name"] == "canonical_dataset_manifest_absent")["passed"] is False
