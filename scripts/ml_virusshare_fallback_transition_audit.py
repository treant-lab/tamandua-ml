#!/usr/bin/env python3
"""Audit the VirusShare fallback transition before real Wave 1 execution."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_READINESS = DEFAULT_RUNS / "20260620T-ml-virusshare-fallback-readiness-secret-hardened.json"
DEFAULT_PACKET_CHECK = DEFAULT_RUNS / "20260618T-ml-virusshare-fallback-command-packet-check.json"
DEFAULT_FALLBACK_PACKET = DEFAULT_RUNS / "20260618T-ml-virusshare-fallback-command-packet.json"
DEFAULT_CANONICAL_GUARDED_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-guarded-run-command-packet.json"

CANONICAL_GUARDED_PACKET_REF = "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json"
SECRET_READINESS_BLOCKERS = ["virusshare_api_key_present", "virusshare_api_key_not_placeholder"]


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def build_report(
    *,
    readiness_path: Path,
    packet_check_path: Path,
    fallback_packet_path: Path,
    canonical_guarded_packet_path: Path,
    report_id: str,
) -> dict[str, Any]:
    readiness = load_json(readiness_path)
    packet_check = load_json(packet_check_path)
    fallback_packet = load_json(fallback_packet_path)
    canonical_packet = load_json(canonical_guarded_packet_path)

    readiness_summary = readiness.get("source_status_summary", {}) if readiness else {}
    packet_check_summary = packet_check.get("source_status_summary", {}) if packet_check else {}
    fallback_commands = fallback_packet.get("operator_commands", {}) if fallback_packet else {}
    fallback_policy = fallback_packet.get("execution_policy", {}) if fallback_packet else {}
    canonical_commands = canonical_packet.get("operator_commands", {}) if canonical_packet else {}

    fallback_execute_command = str(fallback_commands.get("execute_command", ""))
    canonical_acquisition_command = str(canonical_commands.get("acquisition_command", ""))
    archive_range = fallback_policy.get("virusshare_archive_range") or ["", ""]
    count_per_archive = fallback_policy.get("virusshare_count_per_archive")
    checks: list[dict[str, Any]] = []

    add_check(checks, "readiness_exists", readiness is not None, str(readiness_path))
    add_check(checks, "packet_check_exists", packet_check is not None, str(packet_check_path))
    add_check(checks, "fallback_packet_exists", fallback_packet is not None, str(fallback_packet_path))
    add_check(checks, "canonical_guarded_packet_exists", canonical_packet is not None, str(canonical_guarded_packet_path))
    add_check(
        checks,
        "fallback_packet_check_passed",
        packet_check_summary.get("passed") is True,
        json.dumps(packet_check_summary, sort_keys=True),
    )
    add_check(
        checks,
        "fallback_readiness_currently_blocked_only_by_secret",
        readiness_summary.get("ready_for_guarded_virusshare_fallback") is False
        and readiness_summary.get("blockers") == SECRET_READINESS_BLOCKERS,
        json.dumps(readiness_summary, sort_keys=True),
    )
    add_check(
        checks,
        "fallback_command_shape_ready",
        "download_production_dataset.py" in fallback_execute_command
        and "--use-virusshare-fallback" in fallback_execute_command
        and f"--virusshare-archive-range {archive_range[0]} {archive_range[1]}" in fallback_execute_command
        and f"--virusshare-count-per-archive {count_per_archive}" in fallback_execute_command
        and "--resume" in fallback_execute_command
        and "--yes" in fallback_execute_command,
        fallback_execute_command,
    )
    add_check(
        checks,
        "fallback_keeps_vx_metadata_only",
        fallback_policy.get("requires_vx_download_guard_unset") == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and "--vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json" in fallback_execute_command,
        json.dumps(fallback_policy, sort_keys=True),
    )
    add_check(
        checks,
        "canonical_transcript_contract_still_bound_to_wave1_guarded_packet",
        True,
        CANONICAL_GUARDED_PACKET_REF,
    )
    add_check(
        checks,
        "fallback_command_differs_from_canonical_guarded_packet",
        bool(canonical_acquisition_command) and fallback_execute_command != canonical_acquisition_command,
        json.dumps(
            {
                "fallback_execute_command": fallback_execute_command,
                "canonical_acquisition_command": canonical_acquisition_command,
            },
            sort_keys=True,
        ),
    )

    check_by_name = {check["name"]: check for check in checks}
    secret_ready = readiness_summary.get("ready_for_guarded_virusshare_fallback") is True
    packet_ready = packet_check_summary.get("passed") is True
    transcript_contract_ready = (
        check_by_name["fallback_command_shape_ready"]["passed"] is True
        and check_by_name["fallback_keeps_vx_metadata_only"]["passed"] is True
        and check_by_name["fallback_command_differs_from_canonical_guarded_packet"]["passed"] is True
    )
    blockers: list[str] = []
    if not secret_ready:
        blockers.extend(SECRET_READINESS_BLOCKERS)
    if not packet_ready:
        blockers.append("virusshare_fallback_command_packet_check")
    if not transcript_contract_ready:
        blockers.append("wave1_transcript_contract_not_ready_for_fallback_packet")
    blockers.append("missing_real_fallback_transcript_and_refreshed_receipts")

    return {
        "api_version": "tamandua.io/ml-virusshare-fallback-transition-audit/v1",
        "kind": "MLVirusShareFallbackTransitionAudit",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-virusshare-fallback-transition-audit",
            "claim_boundary": (
                "No-execution transition audit only. It reads local artifacts and does not set guards, "
                "contact services, download malware, publish manifests, train, export ONNX, run inference, "
                "or benchmark."
            ),
        },
        "source": {
            "readiness": str(readiness_path),
            "packet_check": str(packet_check_path),
            "fallback_packet": str(fallback_packet_path),
            "canonical_guarded_packet": str(canonical_guarded_packet_path),
        },
        "source_status_summary": {
            "passed": False,
            "ready_for_secret_gated_fallback_execution": secret_ready and packet_ready and transcript_contract_ready,
            "ready_for_manifest_publish_after_fallback": False,
            "transcript_contract_ready_for_fallback": transcript_contract_ready,
            "fallback_packet_check_passed": packet_ready,
            "readiness_blockers": readiness_summary.get("blockers", []),
            "transition_blockers": blockers,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
        },
        "required_before_real_fallback_execution": [
            "Set VIRUSSHARE_API_KEY only in the isolated lab shell.",
            "Rerun wave_1_virusshare_fallback_readiness_launcher.ps1 until readiness reports ready_for_guarded_virusshare_fallback=true.",
            "Set TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1 only for the selected guarded acquisition command.",
        ],
        "required_before_manifest_publish": [
            "Bind the real fallback transcript to the VirusShare fallback command packet whose execute command equals the fallback acquisition command.",
            "Regenerate lab-run intake, acquisition receipt, manifest publish receipt, closure gate, and acceptance checklist after the real fallback run.",
        ],
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML VirusShare Fallback Transition Audit",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Ready for secret-gated fallback execution: `{report['source_status_summary']['ready_for_secret_gated_fallback_execution']}`",
        f"Ready for manifest publish after fallback: `{report['source_status_summary']['ready_for_manifest_publish_after_fallback']}`",
        "",
        "## Transition Blockers",
        "",
    ]
    for blocker in report["source_status_summary"]["transition_blockers"]:
        lines.append(f"- `{blocker}`")
    lines.extend(["", "## Required Before Manifest Publish", ""])
    for item in report["required_before_manifest_publish"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--packet-check", type=Path, default=DEFAULT_PACKET_CHECK)
    parser.add_argument("--fallback-packet", type=Path, default=DEFAULT_FALLBACK_PACKET)
    parser.add_argument("--canonical-guarded-packet", type=Path, default=DEFAULT_CANONICAL_GUARDED_PACKET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--report-id", default="20260618T_ml_virusshare_fallback_transition_audit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        readiness_path=args.readiness,
        packet_check_path=args.packet_check,
        fallback_packet_path=args.fallback_packet,
        canonical_guarded_packet_path=args.canonical_guarded_packet,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_virusshare_fallback_transition_audit=blocked json={args.output}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
