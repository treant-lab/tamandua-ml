#!/usr/bin/env python3
"""
Run the next launchable Tamandua ML action from a validated execution status.

Default mode is validation-only. Real execution requires --execute and the
action-specific TAMANDUA_ALLOW_* guard env already set to 1.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import ContractError, load_json, validate_execution_status  # noqa: E402


EXECUTABLE_ACTION_TYPES = {"launch_package", "refresh_post_acquisition_receipts", "publish_dataset_manifest"}
NON_EXECUTABLE_ACTION_TYPES = {"set_required_env", "fix_required_env"}

NO_REAL_OPERATION_MARKERS = {
    "launch_package": (
        "Real acquisition was not executed",
        "ML-1 candidate training/export/benchmark was not executed",
        "ML-2 ONNX parity and ML-3 agent fixture checks were not executed",
        "ML-4 live service benchmark was not executed",
        "ML-5 full pipeline replay was not executed",
        "ML-6 holdout robustness benchmark was not executed",
    ),
    "publish_dataset_manifest": ("Sanitized dataset manifest was not published",),
    "refresh_post_acquisition_receipts": (
        "Wave 1 lab run intake is not ready",
        "Wave 1 receipts are complete",
        "Acquisition receipt is ready",
    ),
}


def launchable_actions(status: dict[str, Any]) -> list[dict[str, Any]]:
    actions = [
        action
        for action in status.get("next_actions", [])
        if action.get("action_type") in EXECUTABLE_ACTION_TYPES
    ]
    return sorted(actions, key=lambda action: int(action["priority"]))


def select_action(status: dict[str, Any], priority: int | None = None) -> dict[str, Any]:
    if priority is not None:
        for action in status.get("next_actions", []):
            if int(action.get("priority", -1)) == priority:
                if action.get("action_type") not in EXECUTABLE_ACTION_TYPES:
                    raise ValueError(f"next action priority {priority} is not executable: {action.get('action_type')}")
                return action
        raise ValueError(f"next action priority {priority} was not found")

    actions = launchable_actions(status)
    if not actions:
        status_actions = sorted(status.get("next_actions", []), key=lambda action: int(action["priority"]))
        for action in status_actions:
            if action.get("action_type") in NON_EXECUTABLE_ACTION_TYPES:
                return action
        raise ValueError("execution status does not contain a launchable next action")
    return actions[0]


def command_for_action(action: dict[str, Any], *, execute: bool, environ: dict[str, str]) -> str:
    if not execute:
        if action.get("action_type") in NON_EXECUTABLE_ACTION_TYPES:
            env = str(action.get("env", ""))
            return f"blocked:{action['action_type']}:{env}"
        command = action.get("validation_command")
        if not command:
            raise ValueError(f"launch action {action['package_id']} has no validation_command")
        return str(command)

    guard = str(action.get("execute_guard_env") or "")
    if not guard.startswith("TAMANDUA_ALLOW_"):
        raise ValueError(f"launch action {action['package_id']} has invalid execute guard: {guard!r}")
    if environ.get(guard) != "1":
        raise PermissionError(f"set {guard}=1 before running --execute for {action['package_id']}")
    command = action.get("execute_command")
    if not command:
        raise ValueError(f"launch action {action['package_id']} has no execute_command")
    return str(command)


def env_item(name: str, environ: dict[str, str]) -> dict[str, Any]:
    value = environ.get(name, "")
    placeholder = value.startswith("<") and value.endswith(">")
    present = bool(value.strip()) and not placeholder
    item: dict[str, Any] = {
        "name": name,
        "present": present,
        "placeholder": placeholder,
        "value_redacted": "present" if present else "missing_or_placeholder",
    }
    if name == "TAMANDUA_ML_DATA_ROOT":
        outside_repo = False
        if present:
            try:
                Path(value).expanduser().resolve().relative_to(ROOT.resolve())
                outside_repo = False
            except ValueError:
                outside_repo = True
        item["outside_repo"] = outside_repo
    return item


def env_snapshot(status: dict[str, Any], action: dict[str, Any], environ: dict[str, str]) -> dict[str, Any]:
    names = sorted({str(item["name"]) for item in status.get("required_env", []) if item.get("name")})
    guard = action.get("execute_guard_env")
    return {
        "status_required_env": [env_item(name, environ) for name in names],
        "execute_guard_env": (
            {
                "name": str(guard),
                "present": environ.get(str(guard)) == "1",
                "value_redacted": "present" if environ.get(str(guard)) == "1" else "missing_or_placeholder",
            }
            if guard
            else None
        ),
    }


def safety_assertions(
    *,
    action: dict[str, Any],
    command: str,
    env_snapshot_data: dict[str, Any],
    execute: bool,
    returncode: int | None,
    stdout: str,
    stderr: str,
) -> dict[str, bool]:
    guard_snapshot = env_snapshot_data.get("execute_guard_env")
    data_root = next(
        (
            item
            for item in env_snapshot_data.get("status_required_env", [])
            if isinstance(item, dict) and item.get("name") == "TAMANDUA_ML_DATA_ROOT"
        ),
        {},
    )
    action_type = str(action.get("action_type", ""))
    guard = str(action.get("execute_guard_env") or "")
    no_real_operation_evidence = any(
        marker in stdout for marker in NO_REAL_OPERATION_MARKERS.get(action_type, ())
    )
    guarded_command_printed = bool(
        guard
        and (
            f"{guard}=1" in stdout
            or f"$env:{guard} = '1'" in stdout
        )
        and (
            "Command that would run after -Execute" in stdout
            or "Commands that would run after -Execute" in stdout
        )
    )
    return {
        "command_validation_only": not execute and " -Execute" not in command and not command.rstrip().endswith("-Execute"),
        "execute_guard_absent": not isinstance(guard_snapshot, dict) or guard_snapshot.get("present") is False,
        "selected_action_only": True,
        "no_success_stderr": returncode != 0 or not stderr.strip(),
        "no_real_operation_evidence": no_real_operation_evidence,
        "guarded_command_printed": guarded_command_printed,
        "no_real_acquisition_evidence": "Real acquisition was not executed" in stdout,
        "guarded_would_run_command_printed": (
            "Command that would run after -Execute with the guard set:" in stdout
            and "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'" in stdout
            and "download_production_dataset.py" in stdout
        )
        or (
            "Command that would run after -Execute and TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1:" in stdout
            and "download_production_dataset.py" in stdout
        ),
        "data_root_outside_repo": data_root.get("outside_repo") is True,
    }


def build_report(
    *,
    status_path: Path,
    action: dict[str, Any],
    command: str,
    env_snapshot_data: dict[str, Any],
    execute: bool,
    returncode: int | None,
    stdout: str = "",
    stderr: str = "",
) -> dict[str, Any]:
    return {
        "api_version": "tamandua.io/ml-next-action-run/v1",
        "kind": "MLNextActionRun",
        "status_ref": str(status_path),
        "mode": "execute" if execute else "validation_only",
        "action": {
            "priority": action["priority"],
            "action_type": action["action_type"],
            "package_id": action["package_id"],
            "wave": action["wave"],
            "execute_guard_env": action.get("execute_guard_env"),
        },
        "command": command,
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "env_snapshot": env_snapshot_data,
        "safety_assertions": safety_assertions(
            action=action,
            command=command,
            env_snapshot_data=env_snapshot_data,
            execute=execute,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
        ),
        "validation_scope": {
            "scope_type": "selected_action_only",
            "selected_package_id": action["package_id"],
            "selected_wave": action["wave"],
            "full_platform_sweep": False,
        },
        "claim_boundary": (
            "Next-action runner evidence only. Validation-only mode does not download malware, "
            "train models, run inference, or contact live services. "
            "This report covers only the selected next action, not the full ML platform validation sweep."
        ),
    }


def run_command(command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )


def write_report(report: dict[str, Any], output: Path | None) -> None:
    if output is None:
        print(json.dumps(report, indent=2))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status",
        type=Path,
        default=Path("docs/benchmarks/runs/20260604T-ml-execution-status.json"),
        help="ML execution status JSON to validate and consume.",
    )
    parser.add_argument("--priority", type=int, default=None, help="Specific next_actions priority to run.")
    parser.add_argument("--execute", action="store_true", help="Run execute_command instead of validation_command.")
    parser.add_argument("--print-only", action="store_true", help="Print the selected command and do not run it.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        status = load_json(args.status)
        validate_execution_status(status, args.status)
        action = select_action(status, args.priority)
        environ = dict(os.environ)
        command = command_for_action(action, execute=args.execute, environ=environ)
        snapshot = env_snapshot(status, action, environ)
    except (ContractError, ValueError, PermissionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.print_only:
        report = build_report(
            status_path=args.status,
            action=action,
            command=command,
            env_snapshot_data=snapshot,
            execute=args.execute,
            returncode=None,
        )
        write_report(report, args.output)
        return 0

    completed = run_command(command)
    report = build_report(
        status_path=args.status,
        action=action,
        command=command,
        env_snapshot_data=snapshot,
        execute=args.execute,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
    write_report(report, args.output)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
