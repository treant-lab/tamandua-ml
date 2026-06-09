from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_guarded_extra_guard_drift_probe as probe  # noqa: E402


def test_build_report_marks_extra_guard_rejected(monkeypatch, tmp_path: Path) -> None:
    preflight = tmp_path / "ml_wave1_execution_environment_preflight.py"
    preflight.write_text("", encoding="utf-8")
    checklist = tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json"
    checklist.write_text("{}", encoding="utf-8")

    def fake_run(*args, **kwargs):
        assert kwargs["env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
        assert kwargs["env"]["TAMANDUA_ALLOW_ML_TRAINING"] == "1"
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="ml_wave1_execution_environment_preflight=blocked\n",
            stderr="",
        )

    monkeypatch.setattr(probe.subprocess, "run", fake_run)
    report = probe.build_report(report_id="test", preflight_script=preflight, checklist_path=checklist)

    assert report["passed"] is True
    assert report["source_status_summary"]["extra_guard_drift_rejected"] is True
    assert report["source_status_summary"]["real_acquisition_not_started"] is True
    assert report["source_status_summary"]["preflight_reported_blocked"] is True
    assert report["probe"]["forced_guard_env"]["TAMANDUA_ALLOW_ML_TRAINING"] == "1"
