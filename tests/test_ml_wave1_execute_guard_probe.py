from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_wave1_execute_guard_probe import build_report


def completed(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["powershell"], returncode=returncode, stdout=stdout, stderr=stderr)


def test_execute_guard_probe_passes_when_launcher_rejects_without_guard(tmp_path: Path) -> None:
    launcher = tmp_path / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text("throw\n", encoding="utf-8")
    direct_cli = tmp_path / "download_production_dataset.py"
    direct_cli.write_text("raise SystemExit(2)\n", encoding="utf-8")

    report = build_report(
        report_id="test_guard",
        launcher=launcher,
        direct_cli=direct_cli,
        data_root=tmp_path / "external-data",
        canonical_manifest=tmp_path / "ml-prod-candidate-v1-dataset-manifest.json",
        completed=completed(
            1,
            stderr=(
                "Set TAMANDUA_ALLOW_ML_REAL_ACQUISITION with "
                "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1' to run real malware/goodware acquisition."
            ),
        ),
        direct_completed=completed(
            2,
            stderr=(
                "Refusing real acquisition: set TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1 "
                "inside the isolated malware lab shell."
            ),
        ),
    )

    assert report["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "execute_rejected_without_guard")["passed"] is True
    assert next(check for check in report["checks"] if check["name"] == "direct_cli_rejected_without_guard")["passed"] is True
    expected_summary = {
        "launcher_exists": True,
        "direct_cli_exists": True,
        "execute_rejected_without_guard": True,
        "direct_cli_rejected_without_guard": True,
        "production_manifest_absent_after_rejection": True,
        "canonical_dataset_manifest_absent_after_rejection": True,
        "guard_env_removed": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "returncode": 1,
        "returncode_nonzero": True,
        "guard_message_present": True,
        "direct_cli_returncode": 2,
        "direct_cli_returncode_nonzero": True,
        "direct_cli_guard_message_present": True,
        "check_count": 6,
        "passed_checks": 6,
        "failed_checks": 0,
        "passed": True,
    }
    for key, value in expected_summary.items():
        assert report["source_status_summary"][key] == value


def test_execute_guard_probe_requires_direct_cli_file_for_green_report(tmp_path: Path) -> None:
    launcher = tmp_path / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text("throw\n", encoding="utf-8")
    direct_cli = tmp_path / "download_production_dataset.py"
    direct_cli.write_text("raise SystemExit(2)\n", encoding="utf-8")

    report = build_report(
        report_id="test_guard",
        launcher=launcher,
        direct_cli=direct_cli,
        data_root=tmp_path / "external-data",
        canonical_manifest=tmp_path / "ml-prod-candidate-v1-dataset-manifest.json",
        completed=completed(
            1,
            stderr=(
                "Set TAMANDUA_ALLOW_ML_REAL_ACQUISITION with "
                "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1' to run real malware/goodware acquisition."
            ),
        ),
        direct_completed=completed(
            2,
            stderr=(
                "Refusing real acquisition: set TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1 "
                "inside the isolated malware lab shell."
            ),
        ),
    )

    assert report["passed"] is True
    assert report["source_status_summary"]["direct_cli_exists"] is True
    assert report["source_status_summary"]["direct_cli_rejected_without_guard"] is True


def test_execute_guard_probe_fails_if_manifest_created_after_rejection(tmp_path: Path) -> None:
    launcher = tmp_path / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text("throw\n", encoding="utf-8")
    direct_cli = tmp_path / "download_production_dataset.py"
    direct_cli.write_text("raise SystemExit(2)\n", encoding="utf-8")
    data_root = tmp_path / "external-data"
    production_manifest = data_root / "production" / "manifest.json"
    production_manifest.parent.mkdir(parents=True)
    production_manifest.write_text("{}", encoding="utf-8")

    report = build_report(
        report_id="test_guard",
        launcher=launcher,
        direct_cli=direct_cli,
        data_root=data_root,
        canonical_manifest=tmp_path / "ml-prod-candidate-v1-dataset-manifest.json",
        completed=completed(
            1,
            stderr=(
                "Set TAMANDUA_ALLOW_ML_REAL_ACQUISITION with "
                "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1' to run real malware/goodware acquisition."
            ),
        ),
        direct_completed=completed(
            2,
            stderr=(
                "Refusing real acquisition: set TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1 "
                "inside the isolated malware lab shell."
            ),
        ),
    )

    assert report["passed"] is False
    assert next(check for check in report["checks"] if check["name"] == "production_manifest_absent_after_rejection")["passed"] is False
    assert report["source_status_summary"]["production_manifest_absent_after_rejection"] is False
    assert report["source_status_summary"]["passed_checks"] == 5
    assert report["source_status_summary"]["failed_checks"] == 1
    assert report["source_status_summary"]["passed"] is False
