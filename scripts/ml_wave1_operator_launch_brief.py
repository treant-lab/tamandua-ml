#!/usr/bin/env python3
"""
Build the Wave 1 operator launch brief from validated no-execution evidence.

This script does not run acquisition. It validates the already-produced Wave 1
contracts, confirms the real manifests are still absent, and emits the exact
validation/execute/refresh/publish commands for an isolated lab operator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    ACQUISITION_DRY_RUN_SCHEMA,
    ACQUISITION_READINESS_SCHEMA,
    EXECUTION_STATUS_SCHEMA,
    ML_LAB_STANDBY_READINESS_SCHEMA,
    ML_LOCAL_TRAINING_READINESS_SCHEMA,
    NEXT_ACTION_RUN_SCHEMA,
    WAVE1_EXECUTE_GUARD_SCHEMA,
    WAVE1_GO_NO_GO_SCHEMA,
    ContractError,
    load_json,
    validate_acquisition_dry_run,
    validate_acquisition_readiness,
    validate_contract,
    validate_execution_status,
    validate_ml_lab_standby_readiness,
    validate_ml_local_training_readiness,
    validate_next_action_run,
    validate_wave1_execute_guard,
    validate_wave1_go_no_go,
)
from ml_goal_snapshot import GOAL_SNAPSHOT  # noqa: E402


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_READINESS = DEFAULT_RUNS / "20260604T-ml-acquisition-readiness.json"
DEFAULT_DRY_RUN = DEFAULT_RUNS / "ml-prod-candidate-v1-acquisition-dry-run.json"
DEFAULT_GO_NO_GO = DEFAULT_RUNS / "20260604T-ml-wave1-go-no-go.json"
DEFAULT_EXECUTE_GUARD = DEFAULT_RUNS / "20260604T-ml-wave1-execute-guard-probe.json"
DEFAULT_NEXT_ACTION_RUN = DEFAULT_RUNS / "20260621T0300Z-ml-next-action-governed-lab-root.run.json"
DEFAULT_LAB_STANDBY_READINESS = DEFAULT_RUNS / "20260604T-ml-lab-standby-readiness.json"
DEFAULT_LOCAL_TRAINING_READINESS = DEFAULT_RUNS / "20260604T-ml-local-training-readiness.json"

NEXT_ACTION_SAFETY_ASSERTIONS = [
    "command_validation_only",
    "execute_guard_absent",
    "selected_action_only",
    "no_success_stderr",
    "no_real_operation_evidence",
    "guarded_command_printed",
    "no_real_acquisition_evidence",
    "guarded_would_run_command_printed",
    "data_root_outside_repo",
]
DEFAULT_LAUNCHER = DEFAULT_HANDOFF / "wave_1_real_acquisition_launcher.ps1"
DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", str(ROOT.parent / "tamandua_ml_lab_data")))
DEFAULT_CANONICAL_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
DEFAULT_TRANSCRIPT_TEMPLATE = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
VX_POLICY = {
    "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
    "vx_archive_download_guard_present": False,
    "vx_download_authorized_by_this_brief": False,
    "vx_inventory_metadata_only": True,
    "vx_samples_allowed_in_training_splits": False,
    "vx_guard_must_remain_unset_for_wave1_acquisition": True,
}
WAVE1_ACQUISITION_PACKAGES = {"ml_data_governed_acquisition", "ml_data_virusshare_fallback"}


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def validate_artifact(path: Path, schema: Path, validator: Any) -> tuple[bool, str]:
    try:
        mode = validate_contract(path, schema, validator)
    except ContractError as exc:
        return False, str(exc)
    return True, f"{path} ({mode})"


def find_next_action(status: dict[str, Any]) -> dict[str, Any] | None:
    for action in status.get("next_actions", []):
        if action.get("priority") == 1 and action.get("package_id") in WAVE1_ACQUISITION_PACKAGES:
            return action
    return None


def command_guard_boundary_summary(operator_sequence: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode = {str(step.get("mode")): step for step in operator_sequence}
    validation_modes = ["prelab_validation", "validation_only", "post_acquisition_refresh"]
    guarded_modes = ["execute", "post_acquisition_publish"]
    validation_only_commands = [
        mode
        for mode in validation_modes
        if "-Execute" not in str(by_mode.get(mode, {}).get("command", ""))
    ]
    guarded_execute_commands = [
        mode
        for mode in guarded_modes
        if "-Execute" in str(by_mode.get(mode, {}).get("command", ""))
    ]
    execute_env = by_mode.get("execute", {}).get("required_env", {})
    publish_env = by_mode.get("post_acquisition_publish", {}).get("required_env", {})
    guarded_env_modes = []
    if isinstance(execute_env, dict) and execute_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1":
        guarded_env_modes.append("execute")
    if isinstance(publish_env, dict) and publish_env.get("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH") == "1":
        guarded_env_modes.append("post_acquisition_publish")
    return {
        "validation_only_command_count": len(validation_only_commands),
        "guarded_execute_command_count": len(guarded_execute_commands),
        "guarded_required_env_count": len(guarded_env_modes),
        "command_guard_boundary_preserved": (
            len(validation_only_commands) == 3
            and len(guarded_execute_commands) == 2
            and len(guarded_env_modes) == 2
        ),
    }


def build_report(
    *,
    report_id: str,
    status_path: Path,
    readiness_path: Path,
    dry_run_path: Path,
    go_no_go_path: Path,
    execute_guard_path: Path,
    next_action_run_path: Path,
    lab_standby_readiness_path: Path,
    local_training_readiness_path: Path,
    launcher: Path,
    data_root: Path,
    canonical_manifest: Path,
    transcript_template: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    production_manifest = data_root / "production" / "manifest.json"
    prelab_launcher = launcher.with_name("ml_prelab_validation_launcher.ps1")
    refresh_launcher = launcher.with_name("wave_1_post_acquisition_refresh_launcher.ps1")
    publish_launcher = launcher.with_name("wave_1_manifest_publish_launcher.ps1")

    for name, path, schema, validator in [
        ("execution_status_valid", status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status),
        ("acquisition_readiness_valid", readiness_path, ACQUISITION_READINESS_SCHEMA, validate_acquisition_readiness),
        ("acquisition_dry_run_valid", dry_run_path, ACQUISITION_DRY_RUN_SCHEMA, validate_acquisition_dry_run),
        ("wave1_go_no_go_valid", go_no_go_path, WAVE1_GO_NO_GO_SCHEMA, validate_wave1_go_no_go),
        ("wave1_execute_guard_valid", execute_guard_path, WAVE1_EXECUTE_GUARD_SCHEMA, validate_wave1_execute_guard),
        ("next_action_run_valid", next_action_run_path, NEXT_ACTION_RUN_SCHEMA, validate_next_action_run),
        (
            "ml_lab_standby_readiness_valid",
            lab_standby_readiness_path,
            ML_LAB_STANDBY_READINESS_SCHEMA,
            validate_ml_lab_standby_readiness,
        ),
        (
            "ml_local_training_readiness_valid",
            local_training_readiness_path,
            ML_LOCAL_TRAINING_READINESS_SCHEMA,
            validate_ml_local_training_readiness,
        ),
    ]:
        passed, detail = validate_artifact(path, schema, validator)
        add_check(checks, name, passed, detail)

    status = load_json(status_path)
    go_no_go = load_json(go_no_go_path)
    execute_guard = load_json(execute_guard_path)
    next_action_run = load_json(next_action_run_path)
    lab_standby = load_json(lab_standby_readiness_path)
    next_action = find_next_action(status)
    next_action_run_action = next_action_run.get("action", {})
    next_action_safety = next_action_run.get("safety_assertions", {})
    next_action_scope = next_action_run.get("validation_scope", {})
    lab_standby_summary = lab_standby.get("source_status_summary", {})
    lab_standby_config = lab_standby.get("configuration", {})
    lab_standby_guard_check = next(
        (
            check
            for check in lab_standby.get("checks", [])
            if isinstance(check, dict) and check.get("name") == "ml_execution_guards_unset"
        ),
        {},
    )
    add_check(
        checks,
        "next_action_is_wave1_guarded_acquisition",
        bool(next_action and next_action.get("execute_guard_env") == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"),
        json.dumps(next_action or {}, sort_keys=True),
    )
    add_check(
        checks,
        "go_no_go_allows_guarded_real_acquisition",
        go_no_go.get("go_for_guarded_real_acquisition") is True,
        f"go_for_guarded_real_acquisition={go_no_go.get('go_for_guarded_real_acquisition')}",
    )
    add_check(
        checks,
        "execute_guard_probe_passed",
        execute_guard.get("passed") is True,
        f"passed={execute_guard.get('passed')} returncode={execute_guard.get('returncode')}",
    )
    add_check(
        checks,
        "ml_lab_standby_guards_unset",
        lab_standby_summary.get("ml_execution_guards_unset") is True
        and not lab_standby_guard_check.get("enabled_guards"),
        f"enabled_guards={lab_standby_guard_check.get('enabled_guards', [])}",
    )
    add_check(
        checks,
        "vx_policy_metadata_only_boundary",
        "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in lab_standby_config.get("required_unset_guard_env", [])
        and not lab_standby_guard_check.get("enabled_guards")
        and VX_POLICY["vx_download_authorized_by_this_brief"] is False
        and VX_POLICY["vx_inventory_metadata_only"] is True
        and VX_POLICY["vx_samples_allowed_in_training_splits"] is False,
        json.dumps(VX_POLICY, sort_keys=True),
    )
    add_check(
        checks,
        "next_action_run_is_selected_wave1_acquisition",
        next_action_run.get("mode") == "validation_only"
        and next_action_run.get("returncode") == 0
        and next_action_run_action.get("package_id") in WAVE1_ACQUISITION_PACKAGES
        and next_action_run_action.get("wave") == 1
        and next_action_scope.get("scope_type") == "selected_action_only"
        and next_action_scope.get("full_platform_sweep") is False,
        json.dumps(
            {
                "mode": next_action_run.get("mode"),
                "returncode": next_action_run.get("returncode"),
                "package_id": next_action_run_action.get("package_id"),
                "wave": next_action_run_action.get("wave"),
                "scope_type": next_action_scope.get("scope_type"),
                "full_platform_sweep": next_action_scope.get("full_platform_sweep"),
            },
            sort_keys=True,
        ),
    )
    for assertion_name in NEXT_ACTION_SAFETY_ASSERTIONS:
        add_check(
            checks,
            f"next_action_safety_{assertion_name}",
            next_action_safety.get(assertion_name) is True,
            f"{assertion_name}={next_action_safety.get(assertion_name)}",
        )
    add_check(checks, "launcher_exists", launcher.exists(), str(launcher))
    add_check(checks, "prelab_validation_launcher_exists", prelab_launcher.exists(), str(prelab_launcher))
    add_check(checks, "post_acquisition_refresh_launcher_exists", refresh_launcher.exists(), str(refresh_launcher))
    add_check(checks, "publish_launcher_exists", publish_launcher.exists(), str(publish_launcher))
    add_check(checks, "lab_transcript_template_exists", transcript_template.exists(), str(transcript_template))
    add_check(checks, "data_root_outside_repo", not data_root.resolve().is_relative_to(ROOT.resolve()), str(data_root))
    add_check(
        checks,
        "production_manifest_absent_before_operator_run",
        not production_manifest.exists(),
        str(production_manifest),
    )
    add_check(
        checks,
        "canonical_dataset_manifest_absent_before_operator_run",
        not canonical_manifest.exists(),
        str(canonical_manifest),
    )

    ready = all(check["passed"] for check in checks)
    prelab_command = f"& '{prelab_launcher}'"
    validation_command = f"& '{launcher}'"
    execute_command = f"& '{launcher}' -Execute"
    refresh_command = f"& '{refresh_launcher}'"
    publish_validation_command = f"& '{publish_launcher}'"
    publish_command = f"& '{publish_launcher}' -Execute"
    operator_sequence = [
        {
            "step": 1,
            "mode": "prelab_validation",
            "required_env": {
                "TAMANDUA_ML_DATA_ROOT": str(data_root),
            },
            "command": prelab_command,
            "claim_boundary": (
                "Runs readiness, benchmark coordination, next-action validation, and critical contract "
                "checks without acquisition or guarded execution."
            ),
        },
        {
            "step": 2,
            "mode": "validation_only",
            "command": validation_command,
            "claim_boundary": "Revalidates Wave 1 contracts and prints the real acquisition command without acquisition.",
        },
        {
            "step": 3,
            "mode": "execute",
            "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
            "required_env": {
                "TAMANDUA_ML_DATA_ROOT": str(data_root),
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
            },
            "command": execute_command,
            "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
            "claim_boundary": (
                "Runs governed MalwareBazaar, vx/InTheWild inventory, and goodware acquisition in the "
                "isolated external data root and writes the structured acquisition transcript for "
                "post-acquisition intake."
            ),
        },
        {
            "step": 4,
            "mode": "post_acquisition_refresh",
            "required_env": {
                "TAMANDUA_ML_DATA_ROOT": str(data_root),
            },
            "command": refresh_command,
            "claim_boundary": (
                "Consumes the acquisition transcript and regenerates Wave 1 acquisition/manifest receipts, "
                "ML-1 readiness, and closure gate after acquisition without publication or training."
            ),
        },
        {
            "step": 5,
            "mode": "post_acquisition_publish",
            "guard_set_command": "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'",
            "required_env": {
                "TAMANDUA_ML_DATA_ROOT": str(data_root),
                "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1",
            },
            "command": publish_command,
            "validation_command": publish_validation_command,
            "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue",
            "claim_boundary": "Runs guarded sanitized hash-only manifest publication after the acquisition receipt is ready.",
        },
    ]
    check_by_name = {str(check["name"]): check for check in checks}
    go_no_go_summary = go_no_go.get("source_status_summary", {}) if isinstance(go_no_go.get("source_status_summary"), dict) else {}
    inherited_goal_snapshot = {
        field: go_no_go_summary.get(field, value)
        for field, value in GOAL_SNAPSHOT.items()
    }
    operator_modes = [str(step["mode"]) for step in operator_sequence]
    command_by_mode = {str(step["mode"]): str(step["command"]) for step in operator_sequence}
    operator_sequence_modes_sha256 = stable_sha256(operator_modes)
    operator_commands_by_mode_sha256 = stable_sha256(command_by_mode)
    guard_boundary = command_guard_boundary_summary(operator_sequence)
    source_status_summary = {
        **inherited_goal_snapshot,
        "execution_status_validated": check_by_name["execution_status_valid"]["passed"] is True,
        "acquisition_readiness_validated": check_by_name["acquisition_readiness_valid"]["passed"] is True,
        "acquisition_dry_run_validated": check_by_name["acquisition_dry_run_valid"]["passed"] is True,
        "wave1_go_no_go_validated": check_by_name["wave1_go_no_go_valid"]["passed"] is True,
        "wave1_execute_guard_validated": check_by_name["wave1_execute_guard_valid"]["passed"] is True,
        "next_action_run_validated": check_by_name["next_action_run_valid"]["passed"] is True,
        "ml_lab_standby_readiness_validated": check_by_name["ml_lab_standby_readiness_valid"]["passed"] is True,
        "ml_lab_standby_guards_unset": check_by_name["ml_lab_standby_guards_unset"]["passed"] is True,
        "ml_lab_standby_required_unset_guard_env": list(lab_standby_config.get("required_unset_guard_env", [])),
        "ml_lab_standby_enabled_guards": list(lab_standby_guard_check.get("enabled_guards", [])),
        "vx_archive_download_guard_env": VX_POLICY["vx_archive_download_guard_env"],
        "vx_archive_download_guard_present": VX_POLICY["vx_archive_download_guard_present"],
        "vx_download_authorized_by_operator_brief": VX_POLICY["vx_download_authorized_by_this_brief"],
        "vx_inventory_metadata_only": VX_POLICY["vx_inventory_metadata_only"],
        "vx_samples_allowed_in_training_splits": VX_POLICY["vx_samples_allowed_in_training_splits"],
        "vx_guard_must_remain_unset_for_wave1_acquisition": VX_POLICY[
            "vx_guard_must_remain_unset_for_wave1_acquisition"
        ],
        "ml_local_training_readiness_validated": (
            check_by_name["ml_local_training_readiness_valid"]["passed"] is True
        ),
        "next_action_run_mode": str(next_action_run.get("mode", "")),
        "next_action_run_returncode": int(next_action_run.get("returncode", -1)),
        "next_action_run_package_id": str(next_action_run_action.get("package_id", "")),
        "next_action_run_wave": int(next_action_run_action.get("wave", -1)),
        "next_action_validation_scope_selected": bool(next_action_safety.get("selected_action_only")),
        "next_action_safety_assertions": {
            str(name): bool(next_action_safety.get(name))
            for name in NEXT_ACTION_SAFETY_ASSERTIONS
        },
        "next_action_safety_assertions_passed": all(
            check_by_name[f"next_action_safety_{name}"]["passed"] is True
            for name in NEXT_ACTION_SAFETY_ASSERTIONS
        ),
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "operator_steps": len(operator_sequence),
        "operator_sequence_modes": operator_modes,
        "operator_sequence_modes_sha256": operator_sequence_modes_sha256,
        "operator_command_modes": sorted(command_by_mode),
        "operator_commands_by_mode": command_by_mode,
        "operator_commands_by_mode_sha256": operator_commands_by_mode_sha256,
        "configuration_paths": {
            "data_root": str(data_root),
            "production_manifest": str(production_manifest),
            "canonical_dataset_manifest": str(canonical_manifest),
            "lab_transcript_template": str(transcript_template),
            "prelab_validation_launcher": str(prelab_launcher),
            "launcher": str(launcher),
            "post_acquisition_refresh_launcher": str(refresh_launcher),
            "publish_launcher": str(publish_launcher),
        },
        "operator_sequence_valid": operator_modes[:5]
        == ["prelab_validation", "validation_only", "execute", "post_acquisition_refresh", "post_acquisition_publish"],
        "prelab_has_data_root": "TAMANDUA_ML_DATA_ROOT" in operator_sequence[0].get("required_env", {}),
        "validation_command_no_execute": "-Execute" not in validation_command,
        "execute_requires_real_acquisition_guard": operator_sequence[2]["required_env"].get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1",
        "execute_command_has_execute": "-Execute" in execute_command,
        "refresh_command_no_execute": "-Execute" not in refresh_command,
        "publish_requires_manifest_guard": operator_sequence[4]["required_env"].get("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH") == "1",
        "publish_validation_no_execute": "-Execute" not in publish_validation_command,
        "publish_command_has_execute": "-Execute" in publish_command,
        **guard_boundary,
        "data_root_outside_repo": check_by_name["data_root_outside_repo"]["passed"] is True,
        "production_manifest_absent": check_by_name["production_manifest_absent_before_operator_run"]["passed"] is True,
        "canonical_dataset_manifest_absent": check_by_name["canonical_dataset_manifest_absent_before_operator_run"]["passed"] is True,
        "ready_for_operator": ready,
    }
    return {
        "api_version": "tamandua.io/ml-wave1-operator-launch-brief/v1",
        "kind": "MLWave1OperatorLaunchBrief",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-operator-launch-brief",
            "claim_boundary": (
                "No-execution operator launch brief only. Does not set acquisition guards, download malware, "
                "collect goodware, publish manifests, train models, run inference, or contact live services."
            ),
        },
        "source_status_summary": source_status_summary,
        "vx_policy": VX_POLICY,
        "configuration": {
            "status_ref": str(status_path),
            "readiness_ref": str(readiness_path),
            "dry_run_ref": str(dry_run_path),
            "go_no_go_ref": str(go_no_go_path),
            "execute_guard_ref": str(execute_guard_path),
            "next_action_run_ref": str(next_action_run_path),
            "ml_lab_standby_readiness_ref": str(lab_standby_readiness_path),
            "ml_local_training_readiness_ref": str(local_training_readiness_path),
            "prelab_validation_launcher": str(prelab_launcher),
            "launcher": str(launcher),
            "post_acquisition_refresh_launcher": str(refresh_launcher),
            "publish_launcher": str(publish_launcher),
            "lab_transcript_template": str(transcript_template),
            "data_root": str(data_root),
            "production_manifest": str(production_manifest),
            "canonical_dataset_manifest": str(canonical_manifest),
        },
        "ready_for_operator": ready,
        "checks": checks,
        "operator_sequence": operator_sequence,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Operator Launch Brief",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for operator: `{report['ready_for_operator']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
    ]
    lines.extend(["## Source Status Summary", ""])
    for key, value in report["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    lines.extend(["", "## Operator Sequence", ""])
    for step in report["operator_sequence"]:
        lines.append(f"### Step {step['step']}: {step['mode']}")
        if step.get("required_env"):
            lines.append("")
            lines.append("Required env:")
            for name, value in step["required_env"].items():
                lines.append(f"- `{name}`: `{value}`")
        lines.extend(["", "Command:", "", "```powershell", step["command"], "```", ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--dry-run", type=Path, default=DEFAULT_DRY_RUN)
    parser.add_argument("--go-no-go", type=Path, default=DEFAULT_GO_NO_GO)
    parser.add_argument("--execute-guard", type=Path, default=DEFAULT_EXECUTE_GUARD)
    parser.add_argument("--next-action-run", type=Path, default=DEFAULT_NEXT_ACTION_RUN)
    parser.add_argument("--ml-lab-standby-readiness", type=Path, default=DEFAULT_LAB_STANDBY_READINESS)
    parser.add_argument("--ml-local-training-readiness", type=Path, default=DEFAULT_LOCAL_TRAINING_READINESS)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    parser.add_argument("--transcript-template", type=Path, default=DEFAULT_TRANSCRIPT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_operator_launch_brief")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        status_path=args.status,
        readiness_path=args.readiness,
        dry_run_path=args.dry_run,
        go_no_go_path=args.go_no_go,
        execute_guard_path=args.execute_guard,
        next_action_run_path=args.next_action_run,
        lab_standby_readiness_path=args.ml_lab_standby_readiness,
        local_training_readiness_path=args.ml_local_training_readiness,
            launcher=args.launcher,
            data_root=args.data_root,
            canonical_manifest=args.canonical_manifest,
            transcript_template=args.transcript_template,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"wave1_operator_launch_brief={'ready' if report['ready_for_operator'] else 'not_ready'} json={args.output}")
    return 0 if report["ready_for_operator"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
