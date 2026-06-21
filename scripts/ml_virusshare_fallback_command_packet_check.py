#!/usr/bin/env python3
"""Validate the no-execution VirusShare fallback command packet."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET = DEFAULT_RUNS / "20260618T-ml-virusshare-fallback-command-packet.json"
DEFAULT_READINESS = DEFAULT_RUNS / "20260620T-ml-virusshare-fallback-readiness-secret-hardened.json"
DEFAULT_DRY_RUN = DEFAULT_RUNS / "20260618T-ml-virusshare-fallback-dry-run.json"
DEFAULT_HASHLIST_PROBE = DEFAULT_RUNS / "20260618T-ml-virusshare-metadata-probe.json"

REAL_ACQUISITION_GUARD_ENV = "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
VX_ARCHIVE_DOWNLOAD_GUARD_ENV = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
METADATA_PROBE_GUARD_ENV = "TAMANDUA_ALLOW_ML_METADATA_PROBE"
VIRUSSHARE_API_KEY_ENV = "VIRUSSHARE_API_KEY"
SECRET_READINESS_BLOCKERS = ["virusshare_api_key_present", "virusshare_api_key_not_placeholder"]


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def _contains_real_secret(value: Any) -> bool:
    text = json.dumps(value, sort_keys=True)
    if "<from isolated lab secret store>" in text:
        text = text.replace("<from isolated lab secret store>", "")
    secret_assignment = re.compile(r"VIRUSSHARE_API_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{12,}")
    return bool(secret_assignment.search(text))


def _contains_api_key_argument(command: str) -> bool:
    lowered = command.lower()
    return "--api-key" in lowered or "apikey=" in lowered or "virusshare_api_key=" in lowered


def _archive_capacity(policy: dict[str, Any]) -> int:
    archive_range = policy.get("virusshare_archive_range")
    count_per_archive = policy.get("virusshare_count_per_archive")
    if not isinstance(archive_range, list) or len(archive_range) != 2:
        return 0
    try:
        start = int(str(archive_range[0]))
        end = int(str(archive_range[1]))
        per_archive = int(count_per_archive)
    except (TypeError, ValueError):
        return 0
    if end < start or per_archive < 1:
        return 0
    return (end - start + 1) * per_archive


def build_report(
    *,
    packet_path: Path,
    readiness_path: Path,
    dry_run_path: Path,
    hashlist_probe_path: Path,
    report_id: str,
) -> dict[str, Any]:
    packet = load_json(packet_path)
    readiness = load_json(readiness_path)
    dry_run = load_json(dry_run_path)
    hashlist_probe = load_json(hashlist_probe_path)

    checks: list[dict[str, Any]] = []
    add_check(checks, "packet_exists", packet is not None, str(packet_path))
    add_check(checks, "readiness_exists", readiness is not None, str(readiness_path))
    add_check(checks, "dry_run_exists", dry_run is not None, str(dry_run_path))
    add_check(checks, "hashlist_probe_exists", hashlist_probe is not None, str(hashlist_probe_path))

    packet = packet or {}
    readiness = readiness or {}
    dry_run = dry_run or {}
    hashlist_probe = hashlist_probe or {}
    packet_summary = packet.get("readiness_snapshot", {})
    readiness_summary = readiness.get("source_status_summary", {})
    dry_config = dry_run.get("configuration", {})
    hash_summary = hashlist_probe.get("source_status_summary", {})
    commands = packet.get("operator_commands", {})
    policy = packet.get("execution_policy", {})
    virusshare_capacity = _archive_capacity(policy)
    expected_samples_per_class = int(policy.get("expected_samples_per_class") or 0)
    packet_blockers = [str(blocker) for blocker in packet_summary.get("blockers", [])]
    readiness_blockers = [str(blocker) for blocker in readiness_summary.get("blockers", [])]
    packet_waits_for_secret = (
        packet_summary.get("ready_for_guarded_virusshare_fallback") is False
        and packet_blockers == SECRET_READINESS_BLOCKERS
    )
    readiness_still_waits_for_secret = (
        readiness_summary.get("ready_for_guarded_virusshare_fallback") is False
        and readiness_blockers == SECRET_READINESS_BLOCKERS
    )
    readiness_secret_ready = (
        readiness_summary.get("ready_for_guarded_virusshare_fallback") is True
        and readiness_summary.get("blockers") == []
        and readiness_summary.get("failed_checks") == 0
    )
    readiness_snapshot_matches = (
        packet_summary.get("ready_for_guarded_virusshare_fallback")
        == readiness_summary.get("ready_for_guarded_virusshare_fallback")
        and packet_summary.get("passed_checks") == readiness_summary.get("passed_checks")
        and packet_summary.get("failed_checks") == readiness_summary.get("failed_checks")
        and packet_summary.get("blockers") == readiness_summary.get("blockers")
        and packet_summary.get("prior_transcript_returncode") == readiness_summary.get("prior_transcript_returncode")
    )
    prior_failed_transcript_absent_now = (
        packet_summary.get("prior_failed_transcript_can_be_superseded") is True
        and packet_summary.get("prior_transcript_returncode") not in (None, 0, "0")
        and readiness_summary.get("prior_transcript_returncode") is None
    )
    readiness_snapshot_matches_or_absent_prior = (
        packet_summary.get("ready_for_guarded_virusshare_fallback")
        == readiness_summary.get("ready_for_guarded_virusshare_fallback")
        and packet_summary.get("passed_checks") == readiness_summary.get("passed_checks")
        and packet_summary.get("failed_checks") == readiness_summary.get("failed_checks")
        and packet_summary.get("blockers") == readiness_summary.get("blockers")
        and prior_failed_transcript_absent_now
    )
    readiness_secret_transition_valid = (
        packet_waits_for_secret
        and readiness_secret_ready
        and packet_summary.get("prior_transcript_returncode") == readiness_summary.get("prior_transcript_returncode")
    )

    add_check(
        checks,
        "packet_contract_shape",
        packet.get("api_version") == "tamandua.io/ml-virusshare-fallback-command-packet/v1"
        and packet.get("kind") == "MLVirusShareFallbackCommandPacket"
        and isinstance(commands, dict)
        and isinstance(policy, dict),
        json.dumps({"api_version": packet.get("api_version"), "kind": packet.get("kind")}, sort_keys=True),
    )
    add_check(
        checks,
        "claim_boundary_no_execution",
        "No-execution" in str(packet.get("metadata", {}).get("claim_boundary", ""))
        and "does not set guards" in str(packet.get("metadata", {}).get("claim_boundary", ""))
        and "download malware" in str(packet.get("metadata", {}).get("claim_boundary", "")),
        str(packet.get("metadata", {}).get("claim_boundary", "")),
    )
    add_check(
        checks,
        "readiness_snapshot_matches_or_secret_transition",
        readiness_snapshot_matches or readiness_snapshot_matches_or_absent_prior or readiness_secret_transition_valid,
        json.dumps(
            {
                "packet": packet_summary,
                "readiness": {
                    "ready_for_guarded_virusshare_fallback": readiness_summary.get("ready_for_guarded_virusshare_fallback"),
                    "passed_checks": readiness_summary.get("passed_checks"),
                    "failed_checks": readiness_summary.get("failed_checks"),
                    "blockers": readiness_summary.get("blockers"),
                    "prior_transcript_returncode": readiness_summary.get("prior_transcript_returncode"),
                },
                "readiness_snapshot_matches_or_absent_prior": readiness_snapshot_matches_or_absent_prior,
                "readiness_secret_transition_valid": readiness_secret_transition_valid,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "hashlist_snapshot_matches_probe",
        packet_summary.get("virusshare_hashlist_ready") == readiness_summary.get("virusshare_hashlist_ready")
        and packet_summary.get("virusshare_hash_count") == hash_summary.get("hash_count")
        and hash_summary.get("downloads_samples") is False
        and hash_summary.get("uses_file_download_api") is False,
        json.dumps(hash_summary, sort_keys=True),
    )
    add_check(
        checks,
        "dry_run_shape_matches_execute_command",
        dry_config.get("use_virusshare_fallback") is True
        and dry_config.get("virusshare_archive_range") == policy.get("virusshare_archive_range")
        and f"--virusshare-archive-range {policy.get('virusshare_archive_range', ['', ''])[0]} {policy.get('virusshare_archive_range', ['', ''])[1]}"
        in str(commands.get("execute_command", ""))
        and f"--virusshare-count-per-archive {policy.get('virusshare_count_per_archive')}" in str(commands.get("execute_command", ""))
        and "--use-virusshare-fallback" in str(commands.get("execute_command", "")),
        json.dumps(
            {
                "dry_run_archive_range": dry_config.get("virusshare_archive_range"),
                "policy_archive_range": policy.get("virusshare_archive_range"),
                "execute_command": commands.get("execute_command"),
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "virusshare_capacity_covers_target",
        virusshare_capacity >= expected_samples_per_class > 0,
        json.dumps(
            {
                "archive_range": policy.get("virusshare_archive_range"),
                "count_per_archive": policy.get("virusshare_count_per_archive"),
                "capacity": virusshare_capacity,
                "expected_samples_per_class": expected_samples_per_class,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "guard_policy_is_explicit",
        commands.get("guard_set_command") == "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"
        and commands.get("guard_cleanup_command")
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
        and commands.get("vx_guard_cleanup_command")
        == "Remove-Item Env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD -ErrorAction SilentlyContinue"
        and commands.get("metadata_guard_cleanup_command")
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_METADATA_PROBE -ErrorAction SilentlyContinue"
        and policy.get("requires_real_acquisition_guard") == REAL_ACQUISITION_GUARD_ENV
        and policy.get("requires_vx_download_guard_unset") == VX_ARCHIVE_DOWNLOAD_GUARD_ENV
        and policy.get("requires_metadata_probe_guard_unset") == METADATA_PROBE_GUARD_ENV,
        json.dumps({"commands": commands, "policy": policy}, sort_keys=True),
    )
    add_check(
        checks,
        "secret_is_placeholder_only",
        VIRUSSHARE_API_KEY_ENV in str(commands.get("virusshare_key_set_command", ""))
        and "<from isolated lab secret store>" in str(commands.get("virusshare_key_set_command", ""))
        and not _contains_real_secret(packet),
        str(commands.get("virusshare_key_set_command", "")),
    )
    execute_command = str(commands.get("execute_command", ""))
    readiness_command = str(commands.get("readiness_command", ""))
    add_check(
        checks,
        "secret_lifecycle_policy_is_explicit",
        policy.get("requires_virusshare_api_key") is True
        and commands.get("virusshare_key_cleanup_command")
        == "Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue"
        and VIRUSSHARE_API_KEY_ENV not in execute_command
        and not _contains_api_key_argument(execute_command)
        and VIRUSSHARE_API_KEY_ENV not in readiness_command,
        json.dumps(
            {
                "requires_virusshare_api_key": policy.get("requires_virusshare_api_key"),
                "virusshare_key_cleanup_command": commands.get("virusshare_key_cleanup_command"),
                "execute_command_contains_api_key_env": VIRUSSHARE_API_KEY_ENV in execute_command,
                "execute_command_contains_api_key_argument": _contains_api_key_argument(execute_command),
                "readiness_command_contains_api_key_env": VIRUSSHARE_API_KEY_ENV in readiness_command,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "secret_transition_policy_valid",
        packet.get("next_step", {}).get("status") == "waiting_for_secret"
        and packet.get("next_step", {}).get("missing") == VIRUSSHARE_API_KEY_ENV
        and packet_waits_for_secret
        and (readiness_still_waits_for_secret or readiness_secret_ready),
        json.dumps(
            {
                "next_step": packet.get("next_step", {}),
                "readiness_still_waits_for_secret": readiness_still_waits_for_secret,
                "readiness_secret_ready": readiness_secret_ready,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "raw_malware_stays_outside_git",
        policy.get("requires_isolated_lab") is True
        and policy.get("requires_data_root_outside_repo") is True
        and policy.get("raw_malware_must_remain_outside_git") is True,
        json.dumps(policy, sort_keys=True),
    )

    passed = all(check["passed"] for check in checks)
    return {
        "api_version": "tamandua.io/ml-virusshare-fallback-command-packet-check/v1",
        "kind": "MLVirusShareFallbackCommandPacketCheck",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-virusshare-fallback-command-packet-check",
            "claim_boundary": (
                "No-execution command packet check only. It reads local JSON artifacts and does not set "
                "guards, contact services, download malware, publish manifests, train, export ONNX, run "
                "inference, or benchmark."
            ),
        },
        "source": {
            "packet": str(packet_path),
            "readiness": str(readiness_path),
            "dry_run": str(dry_run_path),
            "hashlist_probe": str(hashlist_probe_path),
        },
        "source_status_summary": {
            "passed": passed,
            "packet_consistent_for_secret_injection": passed
            and packet_waits_for_secret
            and (readiness_still_waits_for_secret or readiness_secret_ready),
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "blockers": [check["name"] for check in checks if not check["passed"]],
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML VirusShare Fallback Command Packet Check",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Passed: `{report['source_status_summary']['passed']}`",
        f"Packet consistent for secret injection: `{report['source_status_summary']['packet_consistent_for_secret_injection']}`",
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--dry-run", type=Path, default=DEFAULT_DRY_RUN)
    parser.add_argument("--hashlist-probe", type=Path, default=DEFAULT_HASHLIST_PROBE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--report-id", default="20260618T_ml_virusshare_fallback_command_packet_check")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        packet_path=args.packet,
        readiness_path=args.readiness,
        dry_run_path=args.dry_run,
        hashlist_probe_path=args.hashlist_probe,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "passed" if report["source_status_summary"]["passed"] else "failed"
    print(f"ml_virusshare_fallback_command_packet_check={status} json={args.output}")
    return 0 if report["source_status_summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
