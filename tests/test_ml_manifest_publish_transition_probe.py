from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_execution_plan import build_plan, write_handoff
from ml_manifest_publish_transition_probe import build_probe_report, inside_repo, write_synthetic_manifest
from ml_execution_status import build_status
from run_ml_next_action import build_report as build_next_action_report, env_snapshot


def test_write_synthetic_manifest_rejects_repo_root() -> None:
    try:
        write_synthetic_manifest(ROOT / "tmp-transition-probe", overwrite=True)
    except ValueError as exc:
        assert "outside the Git checkout" in str(exc)
    else:
        raise AssertionError("expected repo-local simulation root to fail")


def test_transition_probe_report_accepts_post_acquisition_refresh_action(tmp_path: Path) -> None:
    handoff_dir = tmp_path / "handoff"
    write_handoff(build_plan(environ={}), handoff_dir)
    simulation_root = tmp_path / "external-transition-root"
    source_manifest = write_synthetic_manifest(simulation_root, overwrite=True)
    status = build_status(
        handoff_dir=handoff_dir,
        environ={"TAMANDUA_ML_DATA_ROOT": str(simulation_root)},
        report_id="test_transition_status",
    )
    action = status["next_actions"][0]
    next_action_report = build_next_action_report(
        status_path=tmp_path / "status.json",
        action=action,
        command=action["validation_command"],
        env_snapshot_data=env_snapshot(status, action, {"TAMANDUA_ML_DATA_ROOT": str(simulation_root)}),
        execute=False,
        returncode=0,
        stdout="Wave 1 lab run intake is not ready. Run guarded acquisition first, then rerun this refresh launcher.\n",
        stderr="",
    )

    report = build_probe_report(
        report_id="test_transition_probe",
        simulation_root=simulation_root,
        source_manifest=source_manifest,
        status_path=tmp_path / "status.json",
        next_action_run_path=tmp_path / "run.json",
        status=status,
        next_action_report=next_action_report,
    )

    assert inside_repo(simulation_root) is False
    assert action["action_type"] == "refresh_post_acquisition_receipts"
    assert report["passed"] is True
    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source_status_summary"]["selected_action_type"] == "refresh_post_acquisition_receipts"
    assert report["source_status_summary"]["selected_execute_guard_env"] is None
