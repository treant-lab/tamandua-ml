#!/usr/bin/env python3
"""
Build a no-execution Wave 1 lab run evidence intake report.

This intake checks whether the operator supplied a structured transcript for
the guarded acquisition run and whether the external production manifest exists
after that run. It does not run launchers, acquisition, publication, training,
inference, benchmarks, or live services.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
    WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA,
    WAVE1_EXECUTION_PACKET_CONSISTENCY_SCHEMA,
    WAVE1_EXECUTION_PACKET_SCHEMA,
    ContractError,
    run_jsonschema,
    validate_contract,
    validate_wave1_acquisition_transcript,
    validate_wave1_execution_packet,
    validate_wave1_execution_packet_consistency,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json"
DEFAULT_PACKET_CONSISTENCY = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet-consistency.json"
DEFAULT_ACCEPTANCE = DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.json"
DEFAULT_TRANSCRIPT = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.json"
SANITIZATION_RULES = [
    "replace_resolved_data_root_with_placeholder",
    "replace_raw_data_root_with_placeholder",
    "redact_infected_password_assignment",
    "redact_7z_infected_password_flag",
    "redact_virusshare_api_key",
]

REQUIRED_TRANSCRIPT_FIELDS = [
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

EXPECTED_DATA_ROOT_REF = "external://tamandua-ml-production/ml-prod-candidate-v1"
EXPECTED_VX_POLICY = {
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


def transcript_fields_sha256() -> str:
    payload = json.dumps(REQUIRED_TRANSCRIPT_FIELDS, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sanitization_rules_sha256() -> str:
    payload = json.dumps(SANITIZATION_RULES, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def string_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash(path: Path) -> dict[str, Any]:
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "sha256": file_sha256(path) if exists else None,
    }


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def inside_repo(path: Path) -> bool:
    try:
        path.expanduser().resolve().relative_to(ROOT.resolve())
        return True
    except (OSError, ValueError):
        return False


def is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_datetime_like(value: Any) -> bool:
    if not is_non_empty_string(value):
        return False
    normalized = re.sub(r"(\.\d{6})\d+(Z|[+-]\d{2}:\d{2})$", r"\1\2", str(value))
    try:
        datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_transcript(transcript: dict[str, Any]) -> tuple[bool, list[str], int | None]:
    blockers: list[str] = []
    missing = [field for field in REQUIRED_TRANSCRIPT_FIELDS if field not in transcript]
    blockers.extend(f"missing_transcript_field:{field}" for field in missing)
    if transcript.get("api_version") != "tamandua.io/ml-wave1-acquisition-transcript/v1":
        blockers.append("transcript_api_version_invalid")
    if transcript.get("kind") != "MLWave1AcquisitionTranscript":
        blockers.append("transcript_kind_invalid")
    metadata = transcript.get("metadata")
    if not isinstance(metadata, dict):
        blockers.append("transcript_metadata_invalid")
    elif "raw malware" not in str(metadata.get("claim_boundary", "")).lower():
        blockers.append("transcript_claim_boundary_missing_raw_malware")
    for field in ["started_at", "finished_at"]:
        if field in transcript and not is_datetime_like(transcript[field]):
            blockers.append(f"transcript_{field}_not_datetime")
    for field in ["operator", "lab_host"]:
        if field in transcript and not is_non_empty_string(transcript[field]):
            blockers.append(f"transcript_{field}_empty")
    returncode = transcript.get("returncode")
    if not isinstance(returncode, int):
        blockers.append("transcript_returncode_not_integer")
        parsed_returncode = None
    else:
        parsed_returncode = returncode
        if returncode != 0:
            blockers.append("acquisition_command_returncode_nonzero")
    command = str(transcript.get("command", ""))
    allowed_launchers = (
        "wave_1_real_acquisition_launcher.ps1",
        "wave_1_virusshare_fallback_acquisition_launcher.ps1",
    )
    if not any(launcher in command for launcher in allowed_launchers) or "-Execute" not in command:
        blockers.append("transcript_command_not_guarded_wave1_execute")
    acquisition_command = str(transcript.get("acquisition_command", ""))
    if "download_production_dataset.py" not in acquisition_command:
        blockers.append("transcript_acquisition_command_missing_download_pipeline")
    if "--resume" not in acquisition_command.split():
        blockers.append("transcript_acquisition_command_missing_resume")
    if "--yes" not in acquisition_command.split():
        blockers.append("transcript_acquisition_command_missing_noninteractive_confirmation")
    if "--vx-inventory" not in acquisition_command.split():
        blockers.append("transcript_acquisition_command_missing_vx_inventory")
    if "--dry-run-plan" in acquisition_command.split():
        blockers.append("transcript_acquisition_command_is_dry_run")
    command_hash = transcript.get("acquisition_command_sha256")
    if not isinstance(command_hash, str) or len(command_hash) != 64:
        blockers.append("missing_acquisition_command_sha256")
    elif command_hash != string_sha256(acquisition_command):
        blockers.append("acquisition_command_sha256_mismatch")
    packet_ref = str(transcript.get("guarded_run_command_packet_ref", ""))
    if not packet_ref:
        blockers.append("missing_guarded_run_command_packet_ref")
    else:
        packet_path = Path(packet_ref)
        if not packet_path.is_absolute():
            packet_path = ROOT / packet_path
        if not packet_path.exists():
            blockers.append("missing_guarded_run_command_packet_ref")
        else:
            packet_hash = transcript.get("guarded_run_command_packet_sha256")
            if not isinstance(packet_hash, str) or len(packet_hash) != 64:
                blockers.append("missing_guarded_run_command_packet_sha256")
            elif file_sha256(packet_path) != packet_hash:
                blockers.append("guarded_run_command_packet_sha256_mismatch")
            try:
                packet = load_json(packet_path)
            except (OSError, ValueError, json.JSONDecodeError):
                blockers.append("guarded_run_command_packet_invalid")
            else:
                operator_commands = packet.get("operator_commands", {})
                if not isinstance(operator_commands, dict):
                    blockers.append("guarded_run_command_packet_invalid")
                elif packet.get("api_version") == "tamandua.io/ml-wave1-guarded-run-command-packet/v1" and packet.get("kind") == "MLWave1GuardedRunCommandPacket":
                    if operator_commands.get("acquisition_command") != acquisition_command:
                        blockers.append("guarded_run_command_packet_acquisition_command_mismatch")
                    if packet.get("ready_for_guarded_wave1_acquisition") is not True:
                        blockers.append("guarded_run_command_packet_not_ready")
                elif packet.get("api_version") == "tamandua.io/ml-virusshare-fallback-command-packet/v1" and packet.get("kind") == "MLVirusShareFallbackCommandPacket":
                    if operator_commands.get("execute_command") != acquisition_command:
                        blockers.append("guarded_run_command_packet_acquisition_command_mismatch")
                    policy = packet.get("execution_policy", {})
                    if not isinstance(policy, dict):
                        blockers.append("guarded_run_command_packet_invalid")
                    else:
                        if policy.get("requires_real_acquisition_guard") != "TAMANDUA_ALLOW_ML_REAL_ACQUISITION":
                            blockers.append("guarded_run_command_packet_not_ready")
                        if policy.get("requires_vx_download_guard_unset") != "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD":
                            blockers.append("guarded_run_command_packet_not_ready")
                        if policy.get("raw_malware_must_remain_outside_git") is not True:
                            blockers.append("guarded_run_command_packet_not_ready")
                else:
                    blockers.append("guarded_run_command_packet_invalid")
    guard_env = transcript.get("guard_env", {})
    if not isinstance(guard_env, dict) or guard_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") != "1":
        blockers.append("transcript_missing_acquisition_guard_env")
    vx_policy = transcript.get("vx_policy", {})
    if not isinstance(vx_policy, dict):
        blockers.append("transcript_vx_policy_invalid")
    else:
        if str(vx_policy.get("vx_inventory_ref", "")).replace("/", "\\") != EXPECTED_VX_POLICY["vx_inventory_ref"]:
            blockers.append("transcript_vx_policy_inventory_ref_invalid")
        if vx_policy.get("vx_inventory_metadata_only") is not EXPECTED_VX_POLICY["vx_inventory_metadata_only"]:
            blockers.append("transcript_vx_policy_not_metadata_only")
        if vx_policy.get("vx_samples_in_training_splits") is not EXPECTED_VX_POLICY["vx_samples_in_training_splits"]:
            blockers.append("transcript_vx_policy_allows_training_splits")
        if vx_policy.get("vx_archive_download_guard_env") != EXPECTED_VX_POLICY["vx_archive_download_guard_env"]:
            blockers.append("transcript_vx_policy_guard_env_invalid")
        if vx_policy.get("vx_archive_download_guard_must_be_unset") is not EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"]:
            blockers.append("transcript_vx_policy_guard_not_unset")
    if str(transcript.get("data_root_ref", "")) != EXPECTED_DATA_ROOT_REF:
        blockers.append("transcript_data_root_ref_mismatch")
    if transcript.get("data_root_outside_repo") is not True:
        blockers.append("transcript_data_root_not_marked_outside_repo")
    if "data_root" in transcript:
        blockers.append("transcript_contains_raw_data_root_path")
    if transcript.get("published_logs_are_sanitized") is not True:
        blockers.append("transcript_published_logs_not_marked_sanitized")
    if transcript.get("hashes_cover_published_sanitized_logs") is not True:
        blockers.append("transcript_hashes_do_not_cover_published_sanitized_logs")
    if transcript.get("sanitization_rules_sha256") != sanitization_rules_sha256():
        blockers.append("transcript_sanitization_rules_sha256_mismatch")
    for field, hash_field in [("stdout_ref", "stdout_sha256"), ("stderr_ref", "stderr_sha256")]:
        value = str(transcript.get(field, ""))
        if not value:
            blockers.append(f"missing_{field}")
            continue
        ref_path = Path(value)
        if not ref_path.is_absolute():
            ref_path = ROOT / ref_path
        if not ref_path.exists():
            blockers.append(f"missing_{field}")
            continue
        expected_hash = transcript.get(hash_field)
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            blockers.append(f"missing_{hash_field}")
        elif file_sha256(ref_path) != expected_hash:
            blockers.append(f"{hash_field}_mismatch")
    return not blockers, blockers, parsed_returncode


def build_intake(
    *,
    report_id: str,
    execution_packet_path: Path,
    packet_consistency_path: Path,
    acceptance_checklist_path: Path,
    transcript_path: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    packet_mode = validate_contract(execution_packet_path, WAVE1_EXECUTION_PACKET_SCHEMA, validate_wave1_execution_packet)
    packet = load_json(execution_packet_path)
    add_check(checks, "execution_packet_valid", True, f"{execution_packet_path} ({packet_mode})")

    consistency_mode = validate_contract(
        packet_consistency_path,
        WAVE1_EXECUTION_PACKET_CONSISTENCY_SCHEMA,
        validate_wave1_execution_packet_consistency,
    )
    consistency = load_json(packet_consistency_path)
    packet_consistent = bool(consistency.get("consistent"))
    add_check(checks, "execution_packet_consistency_valid", True, f"{packet_consistency_path} ({consistency_mode})")
    add_check(checks, "execution_packet_consistency_green", packet_consistent, str(consistency.get("blockers", [])))
    if not packet_consistent:
        blockers.append("execution_packet_consistency_not_green")

    acceptance = load_json(acceptance_checklist_path)
    acceptance_error: str | None = None
    try:
        if run_jsonschema(acceptance, WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA, acceptance_checklist_path):
            acceptance_mode = "jsonschema"
        else:
            acceptance_mode = "schema-unavailable"
    except ContractError as exc:
        acceptance_mode = "schema-error"
        acceptance_error = str(exc)
    acceptance_pending = not bool(acceptance.get("accepted_for_ml1"))
    add_check(
        checks,
        "acceptance_checklist_valid",
        acceptance_mode != "schema-error",
        f"{acceptance_checklist_path} ({acceptance_mode})" if acceptance_error is None else acceptance_error,
    )
    if acceptance_error is not None:
        blockers.append("acceptance_checklist_schema_error")
    add_check(checks, "acceptance_pending_before_real_run", acceptance_pending, str(acceptance.get("blockers", [])))
    if not acceptance_pending:
        blockers.append("acceptance_checklist_already_accepted_before_intake")

    production_manifest = Path(packet["configuration"]["production_manifest"])
    canonical_manifest = Path(packet["configuration"]["canonical_dataset_manifest"])
    packet_goal_summary = packet.get("source", {}).get("source_operator_launch_brief_summary", {})
    inherited_goal_snapshot = {
        "goal_complete": bool(packet_goal_summary.get("goal_complete", False)),
        "next_unproven_requirement_id": str(packet_goal_summary.get("next_unproven_requirement_id", "")),
    }
    production_outside_repo = not inside_repo(production_manifest)
    add_check(checks, "production_manifest_outside_repo", production_outside_repo, str(production_manifest))
    if not production_outside_repo:
        blockers.append("production_manifest_inside_repo")
    add_check(
        checks,
        "expected_vx_policy_metadata_only_boundary",
        EXPECTED_VX_POLICY["vx_inventory_metadata_only"] is True
        and EXPECTED_VX_POLICY["vx_samples_in_training_splits"] is False
        and EXPECTED_VX_POLICY["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"] is True,
        json.dumps(EXPECTED_VX_POLICY, sort_keys=True),
    )

    transcript_present = transcript_path.exists()
    add_check(checks, "operator_transcript_present", transcript_present, str(transcript_path))
    transcript_contract_validation = "missing"
    transcript_contract_valid = False
    transcript_valid = False
    returncode: int | None = None
    if transcript_present:
        try:
            transcript_contract_validation = validate_contract(
                transcript_path,
                WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA,
                validate_wave1_acquisition_transcript,
            )
            transcript_contract_valid = transcript_contract_validation in {"jsonschema+built-in", "built-in"}
        except (ContractError, OSError, ValueError, json.JSONDecodeError) as exc:
            transcript_contract_validation = "failed"
            add_check(checks, "operator_transcript_contract_valid", False, str(exc))
            blockers.append("wave1_acquisition_transcript_contract_invalid")
        else:
            add_check(
                checks,
                "operator_transcript_contract_valid",
                transcript_contract_valid,
                f"{transcript_path} ({transcript_contract_validation})",
            )
            if not transcript_contract_valid:
                blockers.append("wave1_acquisition_transcript_contract_invalid")
        try:
            transcript = load_json(transcript_path)
            transcript_shape_valid, transcript_blockers, returncode = validate_transcript(transcript)
            transcript_valid = transcript_contract_valid and transcript_shape_valid
            add_check(checks, "operator_transcript_valid", transcript_valid, ",".join(transcript_blockers) or "ok")
            blockers.extend(transcript_blockers)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            add_check(checks, "operator_transcript_valid", False, str(exc))
            blockers.append("operator_transcript_invalid")
    else:
        add_check(checks, "operator_transcript_contract_valid", False, "transcript absent")
        add_check(checks, "operator_transcript_valid", False, "transcript absent")
        blockers.append("missing_operator_transcript")

    production_manifest_present = production_manifest.exists()
    add_check(checks, "production_manifest_present_after_run", production_manifest_present, str(production_manifest))
    if not production_manifest_present:
        blockers.append("missing_external_production_manifest")

    canonical_present = canonical_manifest.exists()
    add_check(checks, "canonical_dataset_manifest_absent_before_publish", not canonical_present, str(canonical_manifest))
    if canonical_present:
        blockers.append("canonical_dataset_manifest_already_exists_before_publish")

    unique_blockers = sorted(set(blockers))
    ready = not unique_blockers
    if not transcript_present:
        next_action = "Run guarded Wave 1 acquisition in the isolated lab and save the structured transcript JSON before intake."
    elif not production_manifest_present:
        next_action = "Inspect failed acquisition transcript/output, fix the lab run, and rerun guarded acquisition."
    elif not ready:
        next_action = "Fix transcript/path/guard evidence mismatches, then rerun this intake."
    else:
        next_action = "Run wave_1_post_acquisition_refresh_launcher.ps1 to regenerate receipts and ML-1 readiness."

    passed_checks = sum(1 for check in checks if check["passed"] is True)
    failed_checks = sum(1 for check in checks if check["passed"] is not True)
    required_transcript_fields_sha256 = transcript_fields_sha256()
    source_artifact_hashes = {
        "execution_packet": source_hash(execution_packet_path),
        "execution_packet_consistency": source_hash(packet_consistency_path),
        "transcript": source_hash(transcript_path),
    }
    return {
        "api_version": "tamandua.io/ml-wave1-lab-run-intake/v1",
        "kind": "MLWave1LabRunIntake",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-lab-run-intake",
            "claim_boundary": (
                "No-execution Wave 1 lab run intake only. It inspects transcript and artifact state and "
                "does not run launchers, acquisition, publication, training, inference, benchmarks, or live services."
            ),
        },
        "ready_for_post_acquisition_refresh": ready,
        "blockers": unique_blockers,
        "source": {
            "execution_packet": str(execution_packet_path),
            "execution_packet_validation": packet_mode,
            "execution_packet_consistency": str(packet_consistency_path),
            "execution_packet_consistency_validation": consistency_mode,
            "acceptance_checklist": str(acceptance_checklist_path),
            "acceptance_checklist_validation": acceptance_mode,
            "transcript": str(transcript_path),
            "source_status_summary": {
                "ready_for_post_acquisition_refresh": ready,
                "transcript_present": transcript_present,
                "transcript_contract_validation": transcript_contract_validation,
                "transcript_contract_valid": transcript_contract_valid,
                "transcript_valid": transcript_valid,
                "execute_returncode": returncode,
                "execute_succeeded": returncode == 0,
                "production_manifest_present": production_manifest_present,
                "canonical_dataset_manifest_present_before_publish": canonical_present,
                "packet_consistent": packet_consistent,
                "acceptance_pending_before_run": acceptance_pending,
                "expected_vx_inventory_ref": EXPECTED_VX_POLICY["vx_inventory_ref"],
                "expected_vx_inventory_metadata_only": EXPECTED_VX_POLICY["vx_inventory_metadata_only"],
                "expected_vx_samples_in_training_splits": EXPECTED_VX_POLICY["vx_samples_in_training_splits"],
                "expected_vx_archive_download_guard_env": EXPECTED_VX_POLICY["vx_archive_download_guard_env"],
                "expected_vx_archive_download_guard_must_be_unset": EXPECTED_VX_POLICY[
                    "vx_archive_download_guard_must_be_unset"
                ],
                "required_transcript_fields": len(REQUIRED_TRANSCRIPT_FIELDS),
                "required_transcript_field_names": list(REQUIRED_TRANSCRIPT_FIELDS),
                "required_transcript_fields_sha256": required_transcript_fields_sha256,
                "check_count": len(checks),
                "passed_checks": passed_checks,
                "failed_checks": failed_checks,
                "blocker_count": len(unique_blockers),
                "blockers": unique_blockers,
                **inherited_goal_snapshot,
                "next_required_action": next_action,
            },
        },
        "vx_policy": dict(EXPECTED_VX_POLICY),
        "configuration": {
            "execution_packet": str(execution_packet_path),
            "execution_packet_consistency": str(packet_consistency_path),
            "acceptance_checklist": str(acceptance_checklist_path),
            "transcript": str(transcript_path),
            "production_manifest": str(production_manifest),
            "canonical_dataset_manifest": str(canonical_manifest),
        },
        "source_artifact_hashes": source_artifact_hashes,
        "summary": {
            "transcript_present": transcript_present,
            "transcript_contract_validation": transcript_contract_validation,
            "transcript_contract_valid": transcript_contract_valid,
            "transcript_valid": transcript_valid,
            "execute_returncode": returncode,
            "execute_succeeded": returncode == 0,
            "production_manifest_present": production_manifest_present,
            "canonical_dataset_manifest_present_before_publish": canonical_present,
            "packet_consistent": packet_consistent,
            "acceptance_pending_before_run": acceptance_pending,
        },
        "checks": checks,
        "required_transcript_fields": REQUIRED_TRANSCRIPT_FIELDS,
        "required_transcript_fields_sha256": required_transcript_fields_sha256,
        "next_required_action": next_action,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Lab Run Intake",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for post-acquisition refresh: `{report['ready_for_post_acquisition_refresh']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Next Required Action",
        "",
        report["next_required_action"],
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## VX Policy", ""])
    for key, value in report["vx_policy"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Source Fingerprints", ""])
    for name, source_hash_value in report["source_artifact_hashes"].items():
        lines.append(
            f"- `{name}`: `{source_hash_value['sha256']}` "
            f"(`exists={source_hash_value['exists']}`, `{source_hash_value['path']}`)"
        )
    lines.extend(["", "## Blockers", ""])
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Required Transcript Fields", ""])
    lines.extend(f"- `{field}`" for field in report["required_transcript_fields"])
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--execution-packet-consistency", type=Path, default=DEFAULT_PACKET_CONSISTENCY)
    parser.add_argument("--acceptance-checklist", type=Path, default=DEFAULT_ACCEPTANCE)
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_lab_run_intake")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_intake(
            report_id=args.report_id,
            execution_packet_path=args.execution_packet,
            packet_consistency_path=args.execution_packet_consistency,
            acceptance_checklist_path=args.acceptance_checklist,
            transcript_path=args.transcript,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_wave1_lab_run_intake={'ready' if report['ready_for_post_acquisition_refresh'] else 'blocked'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
