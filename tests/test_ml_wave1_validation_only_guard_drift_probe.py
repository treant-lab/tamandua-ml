from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_validation_only_guard_drift_probe as probe  # noqa: E402


def test_build_report_marks_guard_drift_rejected(monkeypatch, tmp_path: Path) -> None:
    launcher = tmp_path / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text("", encoding="utf-8")

    def fake_run(*args, **kwargs):
        assert kwargs["env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="ml_wave1_execution_environment_preflight=blocked\n",
            stderr="Fresh Wave 1 pre-authorization environment preflight failed\n",
        )

    monkeypatch.setattr(probe.subprocess, "run", fake_run)
    report = probe.build_report(report_id="test", launcher_path=launcher)

    assert report["passed"] is True
    assert report["source_status_summary"]["guard_drift_rejected"] is True
    assert report["source_status_summary"]["real_acquisition_not_started"] is True
    assert report["source_status_summary"]["would_run_command_not_printed"] is True
    assert report["probe"]["forced_guard_env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
