#!/usr/bin/env python3
"""Build the no-execution Wave 1 malware source decision artifact."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MALWAREBAZAAR_PROBE = DEFAULT_RUNS / "20260618T-ml-malwarebazaar-metadata-probe.json"
DEFAULT_VIRUSSHARE_READINESS = DEFAULT_RUNS / "20260620T-ml-virusshare-fallback-readiness-secret-hardened.json"
DEFAULT_VIRUSSHARE_PACKET = DEFAULT_RUNS / "20260618T-ml-virusshare-fallback-command-packet.json"
DEFAULT_VX_INVENTORY = DEFAULT_RUNS / "ml-vx-inthewild-inventory.json"


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _status(value: bool) -> str:
    return "ready" if value else "blocked"


def _ref(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def build_report(
    *,
    malwarebazaar_probe_path: Path,
    virusshare_readiness_path: Path,
    virusshare_packet_path: Path,
    vx_inventory_path: Path,
    report_id: str,
) -> dict[str, Any]:
    malwarebazaar_probe = load_json(malwarebazaar_probe_path)
    virusshare_readiness = load_json(virusshare_readiness_path)
    virusshare_packet = load_json(virusshare_packet_path)
    vx_inventory = load_json(vx_inventory_path)

    mb_summary = malwarebazaar_probe.get("source_status_summary", {}) if malwarebazaar_probe else {}
    vs_summary = virusshare_readiness.get("source_status_summary", {}) if virusshare_readiness else {}
    packet_commands = virusshare_packet.get("operator_commands", {}) if virusshare_packet else {}
    vx_metadata = vx_inventory.get("metadata", {}) if vx_inventory else {}

    malwarebazaar_ready = mb_summary.get("ready_for_wave1_network_retry") is True
    virusshare_ready = vs_summary.get("ready_for_guarded_virusshare_fallback") is True
    virusshare_secret_blockers = {"virusshare_api_key_present", "virusshare_api_key_not_placeholder"}
    virusshare_blockers = [str(blocker) for blocker in vs_summary.get("blockers", [])]
    virusshare_waiting_only_for_usable_secret = bool(virusshare_blockers) and set(virusshare_blockers).issubset(
        virusshare_secret_blockers
    )
    vx_allowed_for_training = (
        vx_metadata.get("used_in_training") is True
        and vx_metadata.get("archive_downloaded") is True
        and vx_metadata.get("archive_extraction_performed") is True
    )

    if malwarebazaar_ready:
        selected_route = "malwarebazaar_primary"
        decision_status = "ready_for_guarded_malwarebazaar_retry"
        next_operator_action = "Run the governed Wave 1 MalwareBazaar acquisition launcher in the isolated lab."
    elif virusshare_ready:
        selected_route = "virusshare_fallback"
        decision_status = "ready_for_guarded_virusshare_fallback"
        next_operator_action = "Run the guarded VirusShare fallback acquisition launcher in the isolated lab."
    elif virusshare_waiting_only_for_usable_secret:
        selected_route = "virusshare_fallback"
        decision_status = "waiting_for_usable_virusshare_secret"
        next_operator_action = (
            "Set a real VIRUSSHARE_API_KEY in the isolated lab shell, rerun fallback readiness, "
            "then execute only if ready_for_guarded_virusshare_fallback=true."
        )
    else:
        selected_route = "none"
        decision_status = "blocked"
        next_operator_action = "Resolve source readiness blockers before any real acquisition."

    source_options = [
        {
            "source_id": "malwarebazaar_primary",
            "status": _status(malwarebazaar_ready),
            "ready_for_wave1_network_retry": malwarebazaar_ready,
            "metadata_probe_ref": _ref(malwarebazaar_probe_path),
            "metadata_api_status_code": mb_summary.get("metadata_api_status_code"),
            "metadata_query_status": mb_summary.get("metadata_query_status", ""),
            "sample_metadata_count": mb_summary.get("sample_metadata_count", 0),
            "downloads_samples": False,
            "blocker": None if malwarebazaar_ready else "malwarebazaar_metadata_probe_not_ready",
        },
        {
            "source_id": "virusshare_fallback",
            "status": _status(virusshare_ready),
            "ready_for_guarded_virusshare_fallback": virusshare_ready,
            "readiness_ref": _ref(virusshare_readiness_path),
            "command_packet_ref": _ref(virusshare_packet_path),
            "blockers": vs_summary.get("blockers", []),
            "hashlist_ready": vs_summary.get("virusshare_hashlist_ready"),
            "operator_execute_command": packet_commands.get("execute_command", ""),
        },
        {
            "source_id": "vx_underground_inthewild",
            "status": "holdout_only",
            "inventory_ref": _ref(vx_inventory_path),
            "allowed_for_training": vx_allowed_for_training,
            "inventory_role": vx_metadata.get("inventory_role", ""),
            "archive_downloaded": vx_metadata.get("archive_downloaded"),
            "archive_extraction_performed": vx_metadata.get("archive_extraction_performed"),
            "used_in_training": vx_metadata.get("used_in_training"),
        },
    ]

    blockers: list[str] = []
    if not malwarebazaar_ready:
        blockers.append("malwarebazaar_metadata_probe_not_ready")
    if not virusshare_ready:
        blockers.extend(str(blocker) for blocker in vs_summary.get("blockers", []))
    if vx_allowed_for_training:
        blockers.append("vx_unexpectedly_allowed_for_training")

    return {
        "api_version": "tamandua.io/ml-wave1-source-decision/v1",
        "kind": "MLWave1SourceDecision",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-source-decision",
            "claim_boundary": (
                "No-execution Wave 1 source decision only. It reads local artifacts and does not set guards, "
                "contact services, download malware, publish manifests, train, export ONNX, run inference, "
                "or benchmark."
            ),
        },
        "source": {
            "malwarebazaar_metadata_probe": _ref(malwarebazaar_probe_path),
            "virusshare_fallback_readiness": _ref(virusshare_readiness_path),
            "virusshare_fallback_command_packet": _ref(virusshare_packet_path),
            "vx_inventory": _ref(vx_inventory_path),
        },
        "source_status_summary": {
            "passed": decision_status in {
                "ready_for_guarded_malwarebazaar_retry",
                "ready_for_guarded_virusshare_fallback",
                "waiting_for_virusshare_secret",
                "waiting_for_usable_virusshare_secret",
            },
            "decision_status": decision_status,
            "selected_route": selected_route,
            "malwarebazaar_ready": malwarebazaar_ready,
            "virusshare_ready": virusshare_ready,
            "virusshare_waiting_only_for_secret": virusshare_waiting_only_for_usable_secret,
            "vx_allowed_for_training": vx_allowed_for_training,
            "blockers": blockers,
            "next_operator_action": next_operator_action,
        },
        "source_options": source_options,
        "operator_guardrails": [
            "Do not run real acquisition from this artifact alone; use the guarded Wave 1 launcher.",
            "Keep TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset for Wave 1 training acquisition.",
            "Keep raw malware outside the Git worktree in the isolated lab data root.",
            "Publish a sanitized manifest only after a clean real acquisition transcript and receipt exist.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["source_status_summary"]
    lines = [
        "# ML Wave 1 Source Decision",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Decision status: `{summary['decision_status']}`",
        f"Selected route: `{summary['selected_route']}`",
        f"Next operator action: {summary['next_operator_action']}",
        "",
        "## Source Options",
        "",
    ]
    for option in report["source_options"]:
        lines.append(f"- `{option['source_id']}`: `{option['status']}`")
    lines.extend(["", "## Blockers", ""])
    for blocker in summary["blockers"]:
        lines.append(f"- `{blocker}`")
    lines.extend(["", "## Guardrails", ""])
    for item in report["operator_guardrails"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--malwarebazaar-probe", type=Path, default=DEFAULT_MALWAREBAZAAR_PROBE)
    parser.add_argument("--virusshare-readiness", type=Path, default=DEFAULT_VIRUSSHARE_READINESS)
    parser.add_argument("--virusshare-packet", type=Path, default=DEFAULT_VIRUSSHARE_PACKET)
    parser.add_argument("--vx-inventory", type=Path, default=DEFAULT_VX_INVENTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--report-id", default="20260618T_ml_wave1_source_decision")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        malwarebazaar_probe_path=args.malwarebazaar_probe,
        virusshare_readiness_path=args.virusshare_readiness,
        virusshare_packet_path=args.virusshare_packet,
        vx_inventory_path=args.vx_inventory,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(
        "ml_wave1_source_decision="
        f"{report['source_status_summary']['decision_status']} json={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
