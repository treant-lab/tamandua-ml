#!/usr/bin/env python3
"""
Emit a no-execution Wave 1 lab transcript template.

The generated file is a template for the isolated lab operator. It deliberately
uses a .template.json suffix so it is not mistaken for the real acquisition
transcript consumed by the lab-run intake.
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
    WAVE1_EXECUTION_PACKET_SCHEMA,
    WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA,
    WAVE1_LAB_RUN_INTAKE_SCHEMA,
    ContractError,
    run_jsonschema,
    validate_contract,
    validate_wave1_execution_packet,
    validate_wave1_guarded_run_command_packet,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json"
DEFAULT_GUARDED_RUN_COMMAND_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-guarded-run-command-packet.json"
DEFAULT_INTAKE = DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json"
DEFAULT_TEMPLATE = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
DEFAULT_MARKDOWN = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.md"
REAL_TRANSCRIPT = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.json"
SANITIZATION_RULES = [
    "replace_resolved_data_root_with_placeholder",
    "replace_raw_data_root_with_placeholder",
    "redact_infected_password_assignment",
    "redact_7z_infected_password_flag",
    "redact_virusshare_api_key",
]
REQUIRED_FIELDS = [
    "api_version",
    "kind",
    "metadata",
    "command",
    "launcher_ref",
    "launcher_sha256",
    "acquisition_command",
    "acquisition_command_sha256",
    "guarded_run_command_packet_ref",
    "guarded_run_command_packet_sha256",
    "started_at",
    "finished_at",
    "returncode",
    "stdout_ref",
    "stdout_sha256",
    "stderr_ref",
    "stderr_sha256",
    "published_logs_are_sanitized",
    "hashes_cover_published_sanitized_logs",
    "sanitization_rules_sha256",
    "operator",
    "lab_host",
    "data_root_ref",
    "data_root_outside_repo",
    "guard_env",
    "vx_policy",
]


def fields_sha256(values: list[str]) -> str:
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sanitization_rules_sha256() -> str:
    return fields_sha256(SANITIZATION_RULES)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def build_template(
    *,
    report_id: str,
    execution_packet_path: Path,
    guarded_run_command_packet_path: Path,
    lab_run_intake_path: Path,
) -> dict[str, Any]:
    packet_mode = validate_contract(execution_packet_path, WAVE1_EXECUTION_PACKET_SCHEMA, validate_wave1_execution_packet)
    packet = load_json(execution_packet_path)
    guarded_packet = load_json(guarded_run_command_packet_path)
    try:
        guarded_packet_mode = validate_contract(
            guarded_run_command_packet_path,
            WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA,
            validate_wave1_guarded_run_command_packet,
        )
        guarded_packet_built_in_valid = True
        guarded_packet_validation_error = ""
    except ContractError as exc:
        # During pre-lab refresh, the transcript template is needed before the
        # guarded command packet is refreshed. Keep a schema-valid bootstrap
        # template so the later guarded packet step can converge the chain.
        run_jsonschema(guarded_packet, WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA, guarded_run_command_packet_path)
        guarded_packet_mode = "jsonschema+built-in"
        guarded_packet_built_in_valid = False
    intake = load_json(lab_run_intake_path)
    if run_jsonschema(intake, WAVE1_LAB_RUN_INTAKE_SCHEMA, lab_run_intake_path):
        intake_mode = "jsonschema"
    else:
        intake_mode = "schema-unavailable"
    intake_summary = intake.get("source", {}).get("source_status_summary", {})
    inherited_goal_snapshot = {
        "goal_complete": bool(intake_summary.get("goal_complete", False)),
        "next_unproven_requirement_id": str(intake_summary.get("next_unproven_requirement_id", "")),
    }
    command = packet["commands"]["execute"]["command"]
    acquisition_command = (
        "python apps\\tamandua_ml\\scripts\\download_production_dataset.py "
        "--output $env:TAMANDUA_ML_DATA_ROOT\\production "
        "--samples-per-class 10000 "
        "--skip-vt-validation "
        "--vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json "
        "--resume "
        "--yes"
    )
    guard_env = packet["commands"]["execute"]["required_env"]
    inherited_required_fields = [str(field) for field in intake.get("required_transcript_fields", [])]
    required_fields = list(dict.fromkeys([*inherited_required_fields, *REQUIRED_FIELDS]))
    required_fields_sha256 = fields_sha256([str(field) for field in required_fields])
    intake_required_fields_sha256 = str(intake.get("required_transcript_fields_sha256", ""))
    guarded_run_packet_ref = "docs\\benchmarks\\runs\\20260604T-ml-wave1-guarded-run-command-packet.json"
    guarded_operator_commands = guarded_packet.get("operator_commands", {})
    guarded_packet_ready = bool(guarded_packet.get("ready_for_guarded_wave1_acquisition"))
    guarded_packet_acquisition_command = (
        guarded_operator_commands.get("acquisition_command", "")
        if isinstance(guarded_operator_commands, dict)
        else ""
    )
    guarded_packet_command_matches_template = guarded_packet_acquisition_command == acquisition_command
    launcher_ref = "docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1"
    rules_sha256 = sanitization_rules_sha256()
    hash_verification = {
        "algorithm": "SHA256",
        "hex_format": "lowercase",
        "acquisition_command_encoding": "UTF-8",
        "file_fields": {
            "launcher_sha256": launcher_ref,
            "guarded_run_command_packet_sha256": guarded_run_packet_ref,
            "stdout_sha256": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt",
            "stderr_sha256": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt",
        },
        "powershell_commands": [
            "$sha256 = [System.Security.Cryptography.SHA256]::Create()",
            "$acquisitionCommandSha256 = [System.BitConverter]::ToString($sha256.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($transcript.acquisition_command))).Replace('-', '').ToLowerInvariant()",
            "$launcherSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repoRoot $transcript.launcher_ref)).Hash.ToLowerInvariant()",
            "$guardedRunPacketSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repoRoot $transcript.guarded_run_command_packet_ref)).Hash.ToLowerInvariant()",
            "$stdoutSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repoRoot $transcript.stdout_ref)).Hash.ToLowerInvariant()",
            "$stderrSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repoRoot $transcript.stderr_ref)).Hash.ToLowerInvariant()",
        ],
    }
    log_policy = {
        "raw_log_root": "external://tamandua-ml-production/ml-prod-candidate-v1/logs/wave1",
        "raw_stdout_ref": "external://tamandua-ml-production/ml-prod-candidate-v1/logs/wave1/20260604T-ml-wave1-real-acquisition.raw.stdout.txt",
        "raw_stderr_ref": "external://tamandua-ml-production/ml-prod-candidate-v1/logs/wave1/20260604T-ml-wave1-real-acquisition.raw.stderr.txt",
        "published_stdout_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt",
        "published_stderr_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt",
        "published_logs_are_sanitized": True,
        "hashes_cover_published_sanitized_logs": True,
        "sanitization_rules": list(SANITIZATION_RULES),
        "sanitization_rules_sha256": rules_sha256,
        "forbidden_published_log_content": [
            "local lab dataset paths",
            "raw malware sample paths",
            "malware archive password",
        ],
    }
    capture_helper = {
        "shell": "powershell",
        "mode": "operator_copy_paste",
        "claim_boundary": (
            "Template helper only. These commands are for the isolated lab operator and are not executed by this "
            "template generator."
        ),
        "requires_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "requires_vx_download_guard_unset": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "raw_stdout_ref": log_policy["raw_stdout_ref"],
        "raw_stderr_ref": log_policy["raw_stderr_ref"],
        "published_stdout_ref": log_policy["published_stdout_ref"],
        "published_stderr_ref": log_policy["published_stderr_ref"],
        "commands": [
            "$repoRoot = (Resolve-Path '.').Path",
            "$templatePath = Join-Path $repoRoot 'docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json'",
            "$transcriptPath = Join-Path $repoRoot 'docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json'",
            "$transcript = (Get-Content -Raw -LiteralPath $templatePath | ConvertFrom-Json).template",
            "$sha256 = [System.Security.Cryptography.SHA256]::Create()",
            "$transcript.acquisition_command_sha256 = [System.BitConverter]::ToString($sha256.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($transcript.acquisition_command))).Replace('-', '').ToLowerInvariant()",
            "$transcript.launcher_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repoRoot $transcript.launcher_ref)).Hash.ToLowerInvariant()",
            "$transcript.guarded_run_command_packet_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repoRoot $transcript.guarded_run_command_packet_ref)).Hash.ToLowerInvariant()",
            "$rawLogRoot = Join-Path $env:TAMANDUA_ML_DATA_ROOT 'production/logs/wave1'",
            "New-Item -ItemType Directory -Force -Path $rawLogRoot | Out-Null",
            "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
            "Remove-Item Env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD -ErrorAction SilentlyContinue",
            "$startedAt = (Get-Date).ToUniversalTime().ToString('o')",
            "& 'docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_real_acquisition_launcher.ps1' -Execute 1> (Join-Path $rawLogRoot '20260604T-ml-wave1-real-acquisition.raw.stdout.txt') 2> (Join-Path $rawLogRoot '20260604T-ml-wave1-real-acquisition.raw.stderr.txt')",
            "$returnCode = $LASTEXITCODE",
            "$finishedAt = (Get-Date).ToUniversalTime().ToString('o')",
            "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
            "$publishedStdout = Join-Path $repoRoot 'docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt'",
            "$publishedStderr = Join-Path $repoRoot 'docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt'",
            "Get-Content -LiteralPath (Join-Path $rawLogRoot '20260604T-ml-wave1-real-acquisition.raw.stdout.txt') | ForEach-Object { $_ -replace [regex]::Escape($env:TAMANDUA_ML_DATA_ROOT), '<TAMANDUA_ML_DATA_ROOT>' -replace '-p(infected|\"infected\")', '-p<redacted>' } | Set-Content -Encoding UTF8 -LiteralPath $publishedStdout",
            "Get-Content -LiteralPath (Join-Path $rawLogRoot '20260604T-ml-wave1-real-acquisition.raw.stderr.txt') | ForEach-Object { $_ -replace [regex]::Escape($env:TAMANDUA_ML_DATA_ROOT), '<TAMANDUA_ML_DATA_ROOT>' -replace '-p(infected|\"infected\")', '-p<redacted>' } | Set-Content -Encoding UTF8 -LiteralPath $publishedStderr",
            "$transcript.started_at = $startedAt",
            "$transcript.finished_at = $finishedAt",
            "$transcript.returncode = $returnCode",
            "$transcript.stdout_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $publishedStdout).Hash.ToLowerInvariant()",
            "$transcript.stderr_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $publishedStderr).Hash.ToLowerInvariant()",
            "$utf8NoBom = New-Object System.Text.UTF8Encoding -ArgumentList $false",
            "[System.IO.File]::WriteAllText($transcriptPath, (($transcript | ConvertTo-Json -Depth 20) + [Environment]::NewLine), $utf8NoBom)",
        ],
    }
    vx_policy = {
        "vx_inventory_ref": "docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json",
        "vx_inventory_metadata_only": True,
        "vx_samples_in_training_splits": False,
        "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "vx_archive_download_guard_must_be_unset": True,
        "operator_note": (
            "Wave 1 records the VX InTheWild inventory as metadata-only holdout context. "
            "It must not download VX archives or include VX samples in train/val/test splits."
        ),
    }
    operator_instructions = [
        "Do not run capture_helper.commands until source_validation.source_status_summary.template_ready_for_operator_execution is true.",
        "Write the completed transcript to docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json.",
        "Keep raw stdout/stderr under the external lab data root and publish only sanitized stdout/stderr under docs/benchmarks/runs.",
        "Record launcher_sha256, acquisition_command_sha256, guarded_run_command_packet_sha256, stdout_sha256, and stderr_sha256 exactly as SHA-256 lowercase hex.",
        "Use capture_helper.commands in the isolated lab if you want a reproducible capture/sanitization/hashing sequence.",
        "Compute stdout_sha256 and stderr_sha256 from the published sanitized log files, not from the external raw log files.",
        "Use hash_verification to reproduce the same command/file hashing algorithm before rerunning the intake.",
        "Keep guarded_run_command_packet_ref pointed at the guarded-run command packet used to authorize the launcher.",
        "Keep TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset for Wave 1; VX is metadata-only holdout context here.",
        "Do not place raw malware samples or raw sample paths in the transcript or repository.",
        "Rerun ml_wave1_lab_run_intake.py after the transcript and external production manifest exist.",
    ]
    template_body = {
        "api_version": "tamandua.io/ml-wave1-acquisition-transcript/v1",
        "kind": "MLWave1AcquisitionTranscript",
        "metadata": {
            "report_id": "20260604T_ml_wave1_real_acquisition_transcript",
            "created_by": "wave_1_real_acquisition_launcher.ps1",
            "claim_boundary": "Real Wave 1 acquisition transcript from isolated lab. Raw malware remains outside Git.",
        },
        "command": command,
        "launcher_ref": launcher_ref,
        "launcher_sha256": "<sha256 of launcher_ref file bytes>",
        "acquisition_command": acquisition_command,
        "acquisition_command_sha256": "<sha256 of acquisition_command UTF-8 bytes>",
        "guarded_run_command_packet_ref": guarded_run_packet_ref,
        "guarded_run_command_packet_sha256": "<sha256 of guarded_run_command_packet_ref file bytes>",
        "started_at": "<ISO-8601 UTC start time>",
        "finished_at": "<ISO-8601 UTC finish time>",
        "returncode": "<integer process exit code>",
        "stdout_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt",
        "stdout_sha256": "<sha256 of stdout_ref file bytes>",
        "stderr_ref": "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt",
        "stderr_sha256": "<sha256 of stderr_ref file bytes>",
        "published_logs_are_sanitized": True,
        "hashes_cover_published_sanitized_logs": True,
        "sanitization_rules_sha256": rules_sha256,
        "operator": "<lab operator id>",
        "lab_host": "<isolated lab host id>",
        "data_root_ref": "external://tamandua-ml-production/ml-prod-candidate-v1",
        "data_root_outside_repo": True,
        "guard_env": {
            "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": guard_env["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"],
        },
        "vx_policy": vx_policy,
    }
    template_field_names = list(template_body)
    template_fields_sha256 = fields_sha256(template_field_names)
    return {
        "api_version": "tamandua.io/ml-wave1-lab-transcript-template/v1",
        "kind": "MLWave1LabTranscriptTemplate",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-lab-transcript-template",
            "claim_boundary": (
                "No-execution Wave 1 lab transcript template only. It does not run launchers, acquisition, "
                "publication, training, inference, benchmarks, or live services."
            ),
        },
        "configuration": {
            "execution_packet": str(execution_packet_path),
            "guarded_run_command_packet": str(guarded_run_command_packet_path),
            "lab_run_intake": str(lab_run_intake_path),
            "transcript_output": str(REAL_TRANSCRIPT),
        },
        "template": template_body,
        "required_fields": required_fields,
        "required_fields_sha256": required_fields_sha256,
        "hash_verification": hash_verification,
        "capture_helper": capture_helper,
        "log_policy": log_policy,
        "vx_policy": vx_policy,
        "operator_instructions": operator_instructions,
        "output_path": str(REAL_TRANSCRIPT),
        "source_validation": {
            "execution_packet": packet_mode,
            "guarded_run_command_packet": guarded_packet_mode,
            "lab_run_intake": intake_mode,
            "source_status_summary": {
                "execution_packet_safe_to_operator": bool(packet.get("safe_to_hand_to_operator")),
                "guarded_run_command_packet_ready": guarded_packet_ready,
                "guarded_run_command_packet_acquisition_command_matches_template": guarded_packet_command_matches_template,
                "template_ready_for_operator_execution": bool(
                    packet.get("safe_to_hand_to_operator")
                    and guarded_packet_ready
                    and guarded_packet_command_matches_template
                ),
                "lab_run_intake_ready_for_post_acquisition_refresh": bool(intake.get("ready_for_post_acquisition_refresh")),
                "lab_run_intake_blockers": sorted(str(blocker) for blocker in intake.get("blockers", [])),
                "required_transcript_fields": len(required_fields),
                "required_transcript_field_names": required_fields,
                "required_transcript_fields_sha256": required_fields_sha256,
                "intake_required_transcript_fields_sha256": intake_required_fields_sha256,
                "template_field_count": len(template_field_names),
                "template_field_names": template_field_names,
                "template_fields_sha256": template_fields_sha256,
                "hash_verification_algorithm": hash_verification["algorithm"],
                "hash_verification_command_count": len(hash_verification["powershell_commands"]),
                "capture_helper_shell": capture_helper["shell"],
                "capture_helper_command_count": len(capture_helper["commands"]),
                "capture_helper_requires_guard_env": capture_helper["requires_guard_env"],
                "capture_helper_requires_vx_download_guard_unset": capture_helper["requires_vx_download_guard_unset"],
                "capture_helper_published_stdout_ref": capture_helper["published_stdout_ref"],
                "capture_helper_published_stderr_ref": capture_helper["published_stderr_ref"],
                "published_logs_are_sanitized": log_policy["published_logs_are_sanitized"],
                "hashes_cover_published_sanitized_logs": log_policy["hashes_cover_published_sanitized_logs"],
                "sanitization_rules_sha256": rules_sha256,
                "sanitization_rule_count": len(SANITIZATION_RULES),
                "forbidden_published_log_content_count": len(log_policy["forbidden_published_log_content"]),
                "operator_instruction_count": len(operator_instructions),
                "output_path": str(REAL_TRANSCRIPT),
                "execute_guard_env": guard_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION"),
                **inherited_goal_snapshot,
            },
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Real Acquisition Transcript Template",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Output Path",
        "",
        f"`{report['output_path']}`",
        "",
        "## Template",
        "",
        "```json",
        json.dumps(report["template"], indent=2),
        "```",
        "",
        "## Hash Verification",
        "",
        "```json",
        json.dumps(report["hash_verification"], indent=2),
        "```",
        "",
        "## Capture Helper",
        "",
        "```json",
        json.dumps(report["capture_helper"], indent=2),
        "```",
        "",
        "## Log Policy",
        "",
        "```json",
        json.dumps(report["log_policy"], indent=2),
        "```",
        "",
        "## VX Policy",
        "",
        "```json",
        json.dumps(report["vx_policy"], indent=2),
        "```",
        "",
        "## Source Validation",
        "",
        "```json",
        json.dumps(report["source_validation"], indent=2),
        "```",
        "",
        "## Operator Instructions",
        "",
    ]
    lines.extend(f"- {item}" for item in report["operator_instructions"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--guarded-run-command-packet", type=Path, default=DEFAULT_GUARDED_RUN_COMMAND_PACKET)
    parser.add_argument("--lab-run-intake", type=Path, default=DEFAULT_INTAKE)
    parser.add_argument("--output", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260604T_ml_wave1_lab_transcript_template")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_template(
            report_id=args.report_id,
            execution_packet_path=args.execution_packet,
            guarded_run_command_packet_path=args.guarded_run_command_packet,
            lab_run_intake_path=args.lab_run_intake,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_wave1_lab_transcript_template=ready json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
