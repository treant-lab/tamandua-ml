#!/usr/bin/env python3
"""
Build a no-execution Wave 1 real-acquisition execution packet.

The packet is an operator handoff for the first guarded acquisition run. It
does not set guard env vars, run launchers, download malware, collect goodware,
publish manifests, train models, run inference, or contact live services.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
    WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_wave1_lab_transcript_template,
    validate_wave1_operator_launch_brief,
)
from ml_goal_snapshot import GOAL_SNAPSHOT  # noqa: E402


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_BRIEF = DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.json"


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def command_by_mode(brief: dict[str, Any], mode: str) -> dict[str, Any]:
    for step in brief["operator_sequence"]:
        if step["mode"] == mode:
            return step
    raise ValueError(f"operator brief missing mode: {mode}")


def command_guard_boundary_summary(commands: dict[str, dict[str, Any]]) -> dict[str, Any]:
    validation_modes = ["prelab_validation", "validation_only", "post_acquisition_refresh"]
    guarded_modes = ["execute", "post_acquisition_publish"]
    validation_only_commands = [
        mode
        for mode in validation_modes
        if "-Execute" not in str(commands.get(mode, {}).get("command", ""))
    ]
    guarded_execute_commands = [
        mode
        for mode in guarded_modes
        if "-Execute" in str(commands.get(mode, {}).get("command", ""))
    ]
    execute_env = commands.get("execute", {}).get("required_env", {})
    publish_env = commands.get("post_acquisition_publish", {}).get("required_env", {})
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


def build_packet(*, report_id: str, brief_path: Path) -> dict[str, Any]:
    brief_mode = validate_contract(brief_path, WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA, validate_wave1_operator_launch_brief)
    brief = load_json(brief_path)
    configuration = brief["configuration"]
    transcript_template_path = Path(configuration["lab_transcript_template"])
    transcript_template_mode = validate_contract(
        transcript_template_path,
        WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
        validate_wave1_lab_transcript_template,
    )
    transcript_template = load_json(transcript_template_path)
    acquisition_command = str(transcript_template["template"]["acquisition_command"])
    acquisition_command_sha256 = hashlib.sha256(acquisition_command.encode("utf-8")).hexdigest()
    prelab = command_by_mode(brief, "prelab_validation")
    validation = command_by_mode(brief, "validation_only")
    execute = command_by_mode(brief, "execute")
    refresh = command_by_mode(brief, "post_acquisition_refresh")
    publish = command_by_mode(brief, "post_acquisition_publish")
    brief_checks = brief.get("checks", [])
    brief_sequence = brief.get("operator_sequence", [])
    operator_sequence = [
        {
            "step": int(step["step"]),
            "mode": str(step["mode"]),
            "required_env": dict(step.get("required_env", {})),
            "command": str(step["command"]),
            "claim_boundary": str(step["claim_boundary"]),
        }
        for step in brief_sequence
    ]
    brief_modes = [str(step["mode"]) for step in brief_sequence]
    brief_source_summary = brief.get("source_status_summary", {})
    inherited_goal_snapshot = {
        field: brief_source_summary.get(field, value)
        for field, value in GOAL_SNAPSHOT.items()
    }
    command_by_mode_summary = {str(step["mode"]): str(step["command"]) for step in brief_sequence}
    commands = {
        "prelab_validation": {
            "required_env": prelab["required_env"],
            "command": prelab["command"],
            "claim_boundary": prelab["claim_boundary"],
        },
        "validation_only": {
            "command": validation["command"],
            "claim_boundary": validation["claim_boundary"],
        },
        "execute": {
            "required_env": execute["required_env"],
            "command": execute["command"],
            "claim_boundary": execute["claim_boundary"],
        },
        "post_acquisition_refresh": {
            "required_env": refresh["required_env"],
            "command": refresh["command"],
            "claim_boundary": refresh["claim_boundary"],
        },
        "post_acquisition_publish": {
            "required_env": publish["required_env"],
            "command": publish["command"],
            "claim_boundary": publish["claim_boundary"],
        },
    }
    guard_boundary = command_guard_boundary_summary(commands)
    blockers: list[str] = []
    if not brief["ready_for_operator"]:
        blockers.append("operator_launch_brief_not_ready")
    if Path(configuration["production_manifest"]).exists():
        blockers.append("production_manifest_already_exists")
    if Path(configuration["canonical_dataset_manifest"]).exists():
        blockers.append("canonical_dataset_manifest_already_exists")

    return {
        "api_version": "tamandua.io/ml-wave1-execution-packet/v1",
        "kind": "MLWave1ExecutionPacket",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-execution-packet",
            "claim_boundary": (
                "No-execution Wave 1 execution packet only. It packages operator instructions "
                "and does not set guards, run launchers, acquire samples, publish manifests, "
                "train models, run inference, or contact services."
            ),
        },
        "source": {
            "operator_launch_brief": str(brief_path),
            "operator_launch_brief_validation": brief_mode,
            "lab_transcript_template": str(transcript_template_path),
            "lab_transcript_template_validation": transcript_template_mode,
            "source_operator_launch_brief_summary": {
                **inherited_goal_snapshot,
                "ready_for_operator": bool(brief["ready_for_operator"]),
                "checks": len(brief_checks),
                "check_names": sorted(str(check["name"]) for check in brief_checks),
                "operator_sequence_steps": len(brief_sequence),
                "operator_sequence_modes": brief_modes,
                "operator_sequence_modes_sha256": str(
                    brief_source_summary.get("operator_sequence_modes_sha256", stable_sha256(brief_modes))
                ),
                "operator_commands_by_mode_sha256": str(
                    brief_source_summary.get("operator_commands_by_mode_sha256", stable_sha256(command_by_mode_summary))
                ),
                "next_action_run_validated": bool(brief_source_summary.get("next_action_run_validated")),
                "next_action_run_mode": str(brief_source_summary.get("next_action_run_mode", "")),
                "next_action_run_returncode": int(brief_source_summary.get("next_action_run_returncode", -1)),
                "next_action_run_package_id": str(brief_source_summary.get("next_action_run_package_id", "")),
                "next_action_run_wave": int(brief_source_summary.get("next_action_run_wave", -1)),
                "next_action_validation_scope_selected": bool(
                    brief_source_summary.get("next_action_validation_scope_selected")
                ),
                "next_action_safety_assertions": dict(brief_source_summary.get("next_action_safety_assertions", {})),
                "next_action_safety_assertions_passed": bool(
                    brief_source_summary.get("next_action_safety_assertions_passed")
                ),
                "ml_lab_standby_guards_unset": bool(brief_source_summary.get("ml_lab_standby_guards_unset")),
                "ml_lab_standby_required_unset_guard_env": list(
                    brief_source_summary.get("ml_lab_standby_required_unset_guard_env", [])
                ),
                "ml_lab_standby_enabled_guards": list(
                    brief_source_summary.get("ml_lab_standby_enabled_guards", [])
                ),
                **guard_boundary,
            },
        },
        "authorized_acquisition": {
            "transcript_template": str(transcript_template_path),
            "acquisition_command": acquisition_command,
            "acquisition_command_sha256": acquisition_command_sha256,
        },
        "safe_to_hand_to_operator": not blockers,
        "blockers": blockers,
        "configuration": {
            "data_root": configuration["data_root"],
            "production_manifest": configuration["production_manifest"],
            "canonical_dataset_manifest": configuration["canonical_dataset_manifest"],
            "launcher": configuration["launcher"],
            "post_acquisition_refresh_launcher": configuration["post_acquisition_refresh_launcher"],
            "publish_launcher": configuration["publish_launcher"],
        },
        "operator_sequence": operator_sequence,
        "commands": commands,
        "operator_checklist": [
            "Confirm the run host is an isolated malware lab and raw samples cannot enter the Git checkout.",
            "Run ml_prelab_validation_launcher.ps1 and verify its next-action validation report returns code 0 before setting any acquisition guard.",
            "Verify ml-lab-standby-readiness and ml-local-training-readiness are green in the pre-lab output before execute.",
            "Run the validation-only command first and archive its stdout/stderr.",
            "Set TAMANDUA_ML_DATA_ROOT to the external lab data root before execute.",
            "Before execute, compare authorized_acquisition.acquisition_command_sha256 with the transcript template command hash expectation.",
            "Set $env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1' only for the execute shell.",
            "After acquisition, run the post-acquisition refresh launcher before publishing the sanitized manifest.",
            "Verify the acquisition receipt is ready before publishing the sanitized manifest.",
            "Set $env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1' only for the publish shell.",
        ],
        "artifact_expectations": [
            {
                "artifact": configuration["production_manifest"],
                "scope": "external_lab_only",
                "required_after": "execute",
            },
            {
                "artifact": "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
                "scope": "repo_no_execution_receipt",
                "required_after": "post_acquisition_refresh",
            },
            {
                "artifact": configuration["canonical_dataset_manifest"],
                "scope": "repo_hash_only_manifest",
                "required_after": "post_acquisition_publish",
            },
        ],
        "forbidden_actions": [
            "Do not run execute from a normal developer workstation.",
            "Do not copy raw samples into the repository.",
            "Do not combine guard-env assignment and execute command in a reusable script.",
            "Do not treat acquisition or manifest publication as model-quality evidence.",
        ],
    }


def render_markdown(packet: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Execution Packet",
        "",
        f"Report: `{packet['metadata']['report_id']}`",
        f"Generated: `{packet['metadata']['generated_at']}`",
        f"Safe to hand to operator: `{packet['safe_to_hand_to_operator']}`",
        "",
        "## Claim Boundary",
        "",
        packet["metadata"]["claim_boundary"],
        "",
        "## Blockers",
        "",
    ]
    lines.extend(f"- `{blocker}`" for blocker in packet["blockers"]) if packet["blockers"] else lines.append("- `none`")
    acquisition = packet["authorized_acquisition"]
    lines.extend(
        [
            "",
            "## Authorized Acquisition Command",
            "",
            f"Transcript template: `{acquisition['transcript_template']}`",
            f"Command SHA-256: `{acquisition['acquisition_command_sha256']}`",
            "",
            "```powershell",
            acquisition["acquisition_command"],
            "```",
            "",
        ]
    )
    lines.extend(["## Operator Sequence", ""])
    for step in packet["operator_sequence"]:
        required_env = step.get("required_env", {})
        env_suffix = f" required_env=`{len(required_env)}`" if isinstance(required_env, dict) else ""
        lines.append(f"- `{step['mode']}`{env_suffix}: `{step['command']}`")
    lines.extend(["", "## Commands", ""])
    for name, command in packet["commands"].items():
        lines.append(f"### {name}")
        if command.get("required_env"):
            lines.append("")
            lines.append("Required env:")
            for key, value in command["required_env"].items():
                lines.append(f"- `{key}`: `{value}`")
        lines.extend(["", "```powershell", command["command"], "```", ""])
    lines.extend(["## Operator Checklist", ""])
    lines.extend(f"- {item}" for item in packet["operator_checklist"])
    lines.extend(["", "## Artifact Expectations", ""])
    for item in packet["artifact_expectations"]:
        lines.append(f"- `{item['artifact']}` scope=`{item['scope']}` required_after=`{item['required_after']}`")
    lines.extend(["", "## Forbidden Actions", ""])
    lines.extend(f"- {item}" for item in packet["forbidden_actions"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-launch-brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_execution_packet")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        packet = build_packet(report_id=args.report_id, brief_path=args.operator_launch_brief)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(packet, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(packet), encoding="utf-8")
    print(f"ml_wave1_execution_packet={'ready' if packet['safe_to_hand_to_operator'] else 'blocked'} json={args.output}")
    return 0 if packet["safe_to_hand_to_operator"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
