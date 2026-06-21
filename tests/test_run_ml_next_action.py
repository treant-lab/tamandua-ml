from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_execution_plan import build_plan, write_handoff
from ml_execution_status import build_status
from run_ml_next_action import (
    assert_platform_alignment,
    apply_source_decision,
    build_report,
    command_for_action,
    env_snapshot,
    launchable_actions,
    select_action,
)


def status_with_external_root(tmp_path: Path) -> dict:
    handoff_dir = tmp_path / "handoff"
    write_handoff(build_plan(environ={}), handoff_dir)
    return build_status(
        handoff_dir=handoff_dir,
        environ={
            "TAMANDUA_MALWAREBAZAAR_AUTH_KEY": "mb_live_test_key",
            "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
        },
    )


def test_select_action_defaults_to_first_launchable_package(tmp_path: Path) -> None:
    status = status_with_external_root(tmp_path)

    action = select_action(status)

    assert action["priority"] == 1
    assert action["package_id"] == "ml_data_governed_acquisition"


def test_cli_default_status_uses_source_aware_virusshare_artifact(tmp_path: Path) -> None:
    output = tmp_path / "next-action.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_ml_next_action.py"),
            "--print-only",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status_ref"].replace("\\", "/") == (
        "docs/benchmarks/runs/20260620T-ml-execution-status-virusshare-source-aware.json"
    )
    assert report["action"]["package_id"] == "ml_data_virusshare_fallback"
    assert "wave_1_virusshare_fallback_readiness_launcher.ps1" in report["command"]
    assert "wave_1_real_acquisition_launcher.ps1" not in report["command"]


def test_launchable_actions_excludes_env_and_dependency_actions(tmp_path: Path) -> None:
    status = status_with_external_root(tmp_path)

    actions = launchable_actions(status)

    assert [action["action_type"] for action in actions] == ["launch_package"]


def test_command_for_action_uses_validation_command_by_default(tmp_path: Path) -> None:
    action = select_action(status_with_external_root(tmp_path))

    command = command_for_action(action, execute=False, environ={})

    assert "wave_1_real_acquisition_launcher.ps1" in command
    assert "-Execute" not in command


def test_command_for_action_blocks_execute_without_guard(tmp_path: Path) -> None:
    action = select_action(status_with_external_root(tmp_path))

    try:
        command_for_action(action, execute=True, environ={})
    except PermissionError as exc:
        assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in str(exc)
    else:
        raise AssertionError("expected execute mode without guard env to fail")


def test_command_for_action_allows_execute_with_guard(tmp_path: Path) -> None:
    action = select_action(status_with_external_root(tmp_path))

    command = command_for_action(action, execute=True, environ={"TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1"})

    assert "wave_1_real_acquisition_launcher.ps1" in command
    assert "-Execute" in command


def test_source_decision_overrides_wave1_to_virusshare_readiness(tmp_path: Path) -> None:
    action = select_action(status_with_external_root(tmp_path))
    source_decision = {
        "api_version": "tamandua.io/ml-wave1-source-decision/v1",
        "kind": "MLWave1SourceDecision",
        "source": {
            "virusshare_fallback_readiness": (
                "docs/benchmarks/runs/20260620T-ml-virusshare-fallback-readiness-secret-hardened.json"
            )
        },
        "source_status_summary": {
            "selected_route": "virusshare_fallback",
            "decision_status": "waiting_for_usable_virusshare_secret",
        },
    }

    overridden = apply_source_decision(action, source_decision)

    assert overridden["package_id"] == "ml_data_virusshare_fallback"
    assert "wave_1_virusshare_fallback_readiness_launcher.ps1" in overridden["validation_command"]
    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1" in overridden["execute_command"]
    assert overridden["required_env"] == ["TAMANDUA_ML_DATA_ROOT", "VIRUSSHARE_API_KEY"]


def test_source_decision_does_not_override_env_remediation_action() -> None:
    action = {
        "priority": 1,
        "action_type": "set_required_env",
        "package_id": "ml_data_governed_acquisition",
        "wave": 1,
        "env": "VIRUSSHARE_API_KEY",
    }

    overridden = apply_source_decision(
        action,
        {
            "source_status_summary": {
                "selected_route": "virusshare_fallback",
                "decision_status": "waiting_for_usable_virusshare_secret",
            }
        },
    )

    assert overridden == action


def test_cli_records_env_remediation_without_running_shell(tmp_path: Path) -> None:
    handoff_dir = tmp_path / "handoff"
    write_handoff(build_plan(environ={}), handoff_dir)
    status = build_status(handoff_dir=handoff_dir, environ={})
    status_path = tmp_path / "status.json"
    source_decision_path = tmp_path / "source-decision.json"
    output = tmp_path / "next-action.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    source_decision_path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-wave1-source-decision/v1",
                "kind": "MLWave1SourceDecision",
                "source_status_summary": {
                    "selected_route": "virusshare_fallback",
                    "decision_status": "waiting_for_usable_virusshare_secret",
                },
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_ml_next_action.py"),
            "--status",
            str(status_path),
            "--source-decision",
            str(source_decision_path),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["action"]["action_type"] == "set_required_env"
    assert report["action"]["package_id"] == "ml_data_governed_acquisition"
    assert report["command"] == "blocked:set_required_env:TAMANDUA_ML_DATA_ROOT"
    assert "No execution: required env remediation only." in report["stdout"]
    assert report["stderr"] == ""
    assert report["safety_assertions"]["no_real_operation_evidence"] is True


def test_cli_preserves_virusshare_env_remediation_target(tmp_path: Path) -> None:
    handoff_dir = tmp_path / "handoff"
    write_handoff(build_plan(environ={}), handoff_dir)
    source_decision_path = tmp_path / "source-decision.json"
    source_decision_path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-wave1-source-decision/v1",
                "kind": "MLWave1SourceDecision",
                "source_status_summary": {
                    "selected_route": "virusshare_fallback",
                    "decision_status": "waiting_for_usable_virusshare_secret",
                },
            }
        ),
        encoding="utf-8",
    )
    status = build_status(
        handoff_dir=handoff_dir,
        environ={"TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data")},
        source_decision_path=source_decision_path,
    )
    status_path = tmp_path / "status.json"
    output = tmp_path / "next-action.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_ml_next_action.py"),
            "--status",
            str(status_path),
            "--source-decision",
            str(source_decision_path),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["action"]["action_type"] == "set_required_env"
    assert report["action"]["package_id"] == "ml_data_virusshare_fallback"
    assert report["action"]["env"] == "VIRUSSHARE_API_KEY"
    assert report["command"] == "blocked:set_required_env:VIRUSSHARE_API_KEY"

def test_source_decision_uses_virusshare_acquisition_validation_when_ready(tmp_path: Path) -> None:
    action = select_action(status_with_external_root(tmp_path))
    source_decision = {
        "api_version": "tamandua.io/ml-wave1-source-decision/v1",
        "kind": "MLWave1SourceDecision",
        "source_status_summary": {
            "selected_route": "virusshare_fallback",
            "decision_status": "ready_for_guarded_virusshare_fallback",
        },
    }

    overridden = apply_source_decision(action, source_decision)

    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1" in overridden["validation_command"]


def test_platform_alignment_accepts_virusshare_fallback_for_wave1_governed_acquisition() -> None:
    action = {
        "package_id": "ml_data_virusshare_fallback",
    }
    readiness = {
        "_path": "docs/benchmarks/runs/20260621T0020Z-ml-platform-readiness-command-packet-blockers.json",
        "completion_summary": {"next_unproven_requirement_id": "wave1_governed_acquisition"},
        "next_unblock_actions": [
            {
                "order": 1,
                "requirement_id": "wave1_governed_acquisition",
                "action": "Run the guarded Wave 1 acquisition packet in the isolated lab.",
            }
        ],
    }

    alignment = assert_platform_alignment(action, readiness)

    assert alignment["aligned"] is True
    assert alignment["selected_base_package_id"] == "ml_data_governed_acquisition"
    assert alignment["expected_package_id"] == "ml_data_governed_acquisition"
    assert alignment["next_unblock_action_order"] == 1


def test_platform_alignment_rejects_wrong_selected_package() -> None:
    action = {
        "package_id": "ml4_service_benchmark",
    }
    readiness = {
        "completion_summary": {"next_unproven_requirement_id": "wave1_governed_acquisition"},
        "next_unblock_actions": [],
    }

    try:
        assert_platform_alignment(action, readiness)
    except ValueError as exc:
        assert "wave1_governed_acquisition" in str(exc)
        assert "ml4_service_benchmark" in str(exc)
    else:
        raise AssertionError("expected platform alignment mismatch to fail")


def test_virusshare_override_execute_requires_real_secret(tmp_path: Path) -> None:
    action = apply_source_decision(
        select_action(status_with_external_root(tmp_path)),
        {
            "source_status_summary": {
                "selected_route": "virusshare_fallback",
                "decision_status": "waiting_for_usable_virusshare_secret",
            }
        },
    )

    try:
        command_for_action(
            action,
            execute=True,
            environ={
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
                "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
                "VIRUSSHARE_API_KEY": "<from isolated lab secret store>",
            },
        )
    except PermissionError as exc:
        assert "VIRUSSHARE_API_KEY" in str(exc)
    else:
        raise AssertionError("expected execute mode with placeholder VirusShare key to fail")


def test_virusshare_override_execute_allows_real_secret(tmp_path: Path) -> None:
    action = apply_source_decision(
        select_action(status_with_external_root(tmp_path)),
        {
            "source_status_summary": {
                "selected_route": "virusshare_fallback",
                "decision_status": "ready_for_guarded_virusshare_fallback",
            }
        },
    )

    command = command_for_action(
        action,
        execute=True,
        environ={
            "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
            "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
            "VIRUSSHARE_API_KEY": "vs_live_test_secret",
        },
    )

    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1" in command
    assert "-Execute" in command


def test_runner_selects_manifest_publish_action_when_it_is_next(tmp_path: Path) -> None:
    action = {
        "priority": 1,
        "action_type": "publish_dataset_manifest",
        "package_id": "ml_data_governed_acquisition",
        "wave": 1,
        "validation_command": "Write-Host 'Validation-only mode. Sanitized dataset manifest was not published.'",
        "execute_command": "& 'docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_manifest_publish_launcher.ps1' -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
    }

    assert select_action({"next_actions": [action]}) == action
    assert command_for_action(action, execute=False, environ={}).startswith("Write-Host")

    try:
        command_for_action(action, execute=True, environ={})
    except PermissionError as exc:
        assert "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH" in str(exc)
    else:
        raise AssertionError("expected manifest publish execute without guard env to fail")

    execute_command = command_for_action(
        action,
        execute=True,
        environ={"TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1"},
    )
    assert "wave_1_manifest_publish_launcher.ps1" in execute_command
    assert " -Execute" in execute_command
    assert "publish_dataset_manifest.py" not in execute_command


def test_manifest_publish_validation_report_records_no_publish_evidence() -> None:
    action = {
        "priority": 1,
        "action_type": "publish_dataset_manifest",
        "package_id": "ml_data_governed_acquisition",
        "wave": 1,
        "execute_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
    }
    snapshot = {
        "status_required_env": [
            {
                "name": "TAMANDUA_ML_DATA_ROOT",
                "present": True,
                "placeholder": False,
                "value_redacted": "present",
                "outside_repo": True,
            }
        ],
        "execute_guard_env": {
            "name": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
            "present": False,
            "value_redacted": "missing_or_placeholder",
        },
    }

    report = build_report(
        status_path=Path("docs/benchmarks/runs/20260604T-ml-execution-status.json"),
        action=action,
        command="Write-Host 'Validation-only mode. Sanitized dataset manifest was not published.'",
        env_snapshot_data=snapshot,
        execute=False,
        returncode=0,
        stdout=(
            "Validation-only mode. Sanitized dataset manifest was not published.\n"
            "Guard set command for the isolated publish shell:\n"
            "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'\n"
            "Guard cleanup command after the run:\n"
            "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue\n"
            "Command that would run after -Execute with the guard set:\n"
            ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_manifest_publish_launcher.ps1\n"
        ),
        stderr="",
    )

    assert report["safety_assertions"]["command_validation_only"] is True
    assert report["safety_assertions"]["execute_guard_absent"] is True
    assert report["safety_assertions"]["no_real_operation_evidence"] is True
    assert report["safety_assertions"]["guarded_command_printed"] is True
    assert report["safety_assertions"]["no_real_acquisition_evidence"] is False
    assert report["safety_assertions"]["guarded_would_run_command_printed"] is False
    assert "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'" in report["stdout"]


def test_virusshare_readiness_validation_report_records_no_acquisition_evidence() -> None:
    action = {
        "priority": 1,
        "action_type": "launch_package",
        "package_id": "ml_data_virusshare_fallback",
        "wave": 1,
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "required_env": ["TAMANDUA_ML_DATA_ROOT", "VIRUSSHARE_API_KEY"],
    }
    snapshot = {
        "status_required_env": [
            {
                "name": "VIRUSSHARE_API_KEY",
                "present": False,
                "placeholder": False,
                "value_redacted": "missing_or_placeholder",
            }
        ],
        "execute_guard_env": {
            "name": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "present": False,
            "value_redacted": "missing_or_placeholder",
        },
    }

    report = build_report(
        status_path=Path("docs/benchmarks/runs/20260604T-ml-execution-status.json"),
        action=action,
        command=".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_virusshare_fallback_readiness_launcher.ps1",
        env_snapshot_data=snapshot,
        execute=False,
        returncode=0,
        stdout=(
            "VirusShare fallback readiness refreshed without acquisition.\n"
            "Operator commands from packet:\n"
            "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'\n"
            "python apps\\tamandua_ml\\scripts\\download_production_dataset.py --use-virusshare-fallback\n"
        ),
        stderr="",
    )

    assert report["safety_assertions"]["command_validation_only"] is True
    assert report["safety_assertions"]["no_real_operation_evidence"] is True
    assert report["safety_assertions"]["guarded_command_printed"] is True
    assert report["safety_assertions"]["no_real_acquisition_evidence"] is True
    assert report["safety_assertions"]["guarded_would_run_command_printed"] is True


def test_runner_selects_post_acquisition_refresh_validation_only() -> None:
    action = {
        "priority": 1,
        "action_type": "refresh_post_acquisition_receipts",
        "package_id": "ml_data_governed_acquisition",
        "wave": 1,
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_post_acquisition_refresh_launcher.ps1",
        "execute_guard_env": None,
    }

    assert select_action({"next_actions": [action]}) == action
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in command_for_action(action, execute=False, environ={})

    try:
        command_for_action(action, execute=True, environ={})
    except ValueError as exc:
        assert "invalid execute guard" in str(exc)
    else:
        raise AssertionError("expected refresh execute mode to fail")


def test_env_snapshot_redacts_required_env_and_records_data_root_safety(tmp_path: Path) -> None:
    status = status_with_external_root(tmp_path)
    action = select_action(status)

    snapshot = env_snapshot(
        status,
        action,
        {
            "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
            "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
        },
    )

    data_root = next(item for item in snapshot["status_required_env"] if item["name"] == "TAMANDUA_ML_DATA_ROOT")
    assert data_root["present"] is True
    assert data_root["outside_repo"] is True
    assert "external-ml-data" not in data_root.values()
    assert snapshot["execute_guard_env"] == {
        "name": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "present": True,
        "value_redacted": "present",
    }


def test_env_snapshot_redacts_virusshare_key_for_source_decision_override(tmp_path: Path) -> None:
    status = status_with_external_root(tmp_path)
    action = apply_source_decision(
        select_action(status),
        {
            "source_status_summary": {
                "selected_route": "virusshare_fallback",
                "decision_status": "waiting_for_usable_virusshare_secret",
            }
        },
    )

    snapshot = env_snapshot(
        status,
        action,
        {
            "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
            "VIRUSSHARE_API_KEY": "vs_live_test_secret",
        },
    )

    key_item = next(item for item in snapshot["status_required_env"] if item["name"] == "VIRUSSHARE_API_KEY")
    assert key_item["present"] is True
    assert key_item["value_redacted"] == "present"
    assert "vs_live_test_secret" not in key_item.values()
