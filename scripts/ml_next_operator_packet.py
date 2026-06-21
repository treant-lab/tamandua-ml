#!/usr/bin/env python3
"""Build a compact no-execution operator packet for the next ML gate."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_RUNS = ROOT / "docs" / "benchmarks" / "runs"
DEFAULT_AUTH_PACKET = DEFAULT_RUNS / "20260621T-ml-next-gate-authorization-post-win-template-gate-threading-governed.json"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-next-operator-post-win-template-gate-threading-packet.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-next-operator-post-win-template-gate-threading-packet.md"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _redact_env(required_env: dict[str, Any]) -> dict[str, str]:
    redacted: dict[str, str] = {}
    for name, value in required_env.items():
        if name.endswith("_API_KEY") or "SECRET" in name or "TOKEN" in name:
            redacted[name] = "<redacted: isolated lab secret store>"
        else:
            redacted[name] = str(value)
    return redacted


def _check_no_secret_values(value: Any) -> bool:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=True)
    forbidden_fragments = [
        "VIRUSSHARE_API_KEY=",
        "VIRUSSHARE_API_KEY = '",
        "VIRUSSHARE_API_KEY = \"",
    ]
    return not any(fragment in serialized for fragment in forbidden_fragments)


def _source_auth_for_route(*, route: str, blockers: list[str], summary: dict[str, Any]) -> dict[str, Any]:
    if route == "virusshare_fallback":
        present = "virusshare_api_key_present" not in blockers
        return {
            "selected_route": route,
            "env": "VIRUSSHARE_API_KEY",
            "required_for_selected_route": True,
            "present": present,
            "value_redacted": "present" if present else "absent",
            "operator_note": (
                "Provide VIRUSSHARE_API_KEY from the isolated lab secret store, then rerun readiness and authorization. "
                "Do not paste the value into JSON, markdown, shell history, or mirror artifacts."
            ),
        }

    present = bool(summary.get("malwarebazaar_auth_key_present"))
    return {
        "selected_route": route,
        "env": str(summary.get("effective_source_auth_env", "TAMANDUA_MALWAREBAZAAR_AUTH_KEY")),
        "required_for_selected_route": True,
        "present": present,
        "value_redacted": "present" if present else "absent",
        "operator_note": (
            "Use the MalwareBazaar-governed acquisition launcher in the isolated lab. Keep the acquisition guard "
            "separate from validation and do not publish raw samples or trained weights from this packet."
        ),
    }


def build_report(*, report_id: str, authorization_packet_path: Path) -> dict[str, Any]:
    source = load_json(authorization_packet_path)
    if source.get("kind") != "MLNextGateAuthorizationPacket":
        raise ValueError(f"unexpected authorization packet kind: {source.get('kind')!r}")

    auth = source["authorization"]
    summary = source["source_status_summary"]
    env_remediation_selected = auth.get("action_type") in {"set_required_env", "fix_required_env"}
    operator_sequence = source.get("operator_sequence", [])
    post_execution_sequence = source.get("post_execution_sequence", [])
    execute_step = operator_sequence[1] if len(operator_sequence) > 1 else {}
    manifest_step = post_execution_sequence[1] if len(post_execution_sequence) > 1 else {}
    selected_route = str(
        summary.get("effective_source_route")
        or summary.get("source_decision_selected_route")
        or (
            "virusshare_fallback"
            if auth.get("package_id") == "ml_data_virusshare_fallback"
            else "malwarebazaar_governed_acquisition"
        )
    )
    source_uses_virusshare = selected_route == "virusshare_fallback" or auth.get("package_id") == "ml_data_virusshare_fallback"
    blockers = [str(item) for item in summary.get("virusshare_fallback_blockers", [])] if source_uses_virusshare else []
    if env_remediation_selected:
        blockers.extend(["missing_env:TAMANDUA_ML_DATA_ROOT", "missing_env:VIRUSSHARE_API_KEY"])
    failed_checks = [str(check["name"]) for check in source.get("checks", []) if not check.get("passed")]
    source_auth = _source_auth_for_route(route=selected_route, blockers=blockers, summary=summary)
    pre_run_transcript_state = {
        "pre_execution_contract_validation": str(
            summary.get("wave1_pre_execution_transcript_contract_validation_before_run", "missing")
        ),
        "pre_execution_contract_valid": bool(
            summary.get("wave1_pre_execution_transcript_contract_valid_before_run", False)
        ),
        "pre_execution_contract_missing": bool(
            summary.get("wave1_pre_execution_transcript_contract_missing_before_run", True)
        ),
        "acceptance_intake_contract_validation": str(
            summary.get("wave1_acceptance_intake_transcript_contract_validation", "missing")
        ),
        "acceptance_intake_contract_valid": bool(
            summary.get("wave1_acceptance_intake_transcript_contract_valid", False)
        ),
        "valid_for_manifest_publish": bool(summary.get("wave1_transcript_contract_valid_for_manifest_publish", False)),
        "operator_note": (
            "Treat any existing Wave 1 transcript as stale or invalid until a fresh guarded acquisition transcript "
            "validates after execution; never use pre-run transcript evidence for manifest publication."
        ),
    }
    ready_for_guarded_execution = (
        not env_remediation_selected
        and bool(source.get("authorized_for_guarded_execution"))
        and (bool(summary.get("virusshare_fallback_readiness_ready")) if source_uses_virusshare else bool(source_auth["present"]))
        and not blockers
        and not failed_checks
    )
    publication_decision = "hold_do_not_push"

    checks = [
        {
            "name": "source_authorization_packet_loaded",
            "passed": source.get("kind") == "MLNextGateAuthorizationPacket",
        },
        {
            "name": "validation_command_remains_validation_only",
            "passed": auth["validation_command"] is None
            if env_remediation_selected
            else "-Execute" not in str(auth["validation_command"]),
        },
        {
            "name": "execute_command_remains_guarded",
            "passed": auth["execute_command"] is None and auth["execute_guard_env"] is None
            if env_remediation_selected
            else "-Execute" in str(auth["execute_command"])
            and auth["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        },
        {
            "name": "selected_source_secret_required_but_not_embedded",
            "passed": (
                env_remediation_selected
                or bool(summary.get("virusshare_api_key_required"))
                or bool(summary.get("malwarebazaar_auth_key_required"))
            )
            and _check_no_secret_values(source),
        },
        {
            "name": "vx_archives_not_authorized",
            "passed": source["vx_policy"]["vx_download_authorized_by_this_packet"] is False
            and source["vx_policy"]["vx_inventory_metadata_only"] is True
            and source["vx_policy"]["vx_samples_allowed_in_training_splits"] is False,
        },
        {
            "name": "ml_mirror_publication_hold_preserved",
            "passed": publication_decision == "hold_do_not_push",
        },
    ]

    commands = (
        {
            "env_remediation": {
                "required_env": {
                    "TAMANDUA_ML_DATA_ROOT": "<external isolated lab data root>",
                    "VIRUSSHARE_API_KEY": "<redacted: isolated lab secret store>",
                },
                "rerun_status_command": "python apps\\tamandua_ml\\scripts\\ml_execution_status.py",
                "rerun_readiness_command": (
                    "python apps\\tamandua_ml\\scripts\\ml_virusshare_fallback_readiness_probe.py "
                    "--data-root <external isolated lab data root>"
                ),
                "rerun_authorization_command": (
                    "python apps\\tamandua_ml\\scripts\\ml_next_gate_authorization_packet.py "
                    "--next-action-validation-run docs\\benchmarks\\runs\\20260620T2320Z-ml-next-action-secret-readiness.json"
                ),
                "claim_boundary": "No guarded execution; set env/secret only, then rerun readiness and authorization.",
            }
        }
        if env_remediation_selected
        else {
            "validation": {
                "command": auth["validation_command"],
                "required_env": {},
                "claim_boundary": "Validation-only readiness check; must not set execute guards.",
            },
            "guarded_execute": {
                "guard_set_command": execute_step["guard_set_command"],
                "command": auth["execute_command"],
                "required_env": _redact_env(dict(execute_step["required_env"])),
                "guard_cleanup_command": execute_step["guard_cleanup_command"],
                "claim_boundary": "Run only inside the isolated malware lab after selected source auth and data-root checks pass.",
            },
            "post_acquisition": {
                "refresh_command": post_execution_sequence[0]["command"],
                "manifest_guard_set_command": manifest_step["guard_set_command"],
                "manifest_publish_command": manifest_step["command"],
                "manifest_guard_cleanup_command": manifest_step["guard_cleanup_command"],
                "post_manifest_refresh_command": post_execution_sequence[2]["command"],
            },
        }
    )

    return {
        "api_version": "tamandua.io/ml-next-operator-packet/v1",
        "kind": "MLNextOperatorPacket",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-next-operator-packet",
            "claim_boundary": (
                "No-execution operator digest only. It does not set guards, acquire samples, publish manifests, "
                "train models, export ONNX, run inference, run benchmarks, push mirrors, or contact live services."
            ),
        },
        "source_authorization_packet": str(authorization_packet_path),
        "operator_decision": {
            "package_id": auth["package_id"],
            "ready_for_guarded_execution": ready_for_guarded_execution,
            "authorized_for_guarded_execution": bool(source.get("authorized_for_guarded_execution")),
            "publication_decision": publication_decision,
            "publication_reason": (
                "Guarded acquisition may proceed when ready, but ML mirror publication remains held until dataset, model, "
                "ONNX, agent, platform replay, and holdout gates produce production evidence."
            ),
            "blockers": blockers,
            "failed_authorization_checks": failed_checks,
        },
        "source_auth": source_auth,
        "pre_run_transcript_state": pre_run_transcript_state,
        "commands": commands,
        "safety_invariants": {
            "vx_archive_download_guard_env": source["vx_policy"]["vx_archive_download_guard_env"],
            "vx_archive_download_guard_must_remain_unset": True,
            "vx_download_authorized_by_this_packet": False,
            "vx_inventory_metadata_only": True,
            "vx_samples_allowed_in_training_splits": False,
            "raw_samples_allowed_in_git": False,
            "data_root_must_be_outside_repo": True,
            "source_mirror_code_and_metadata_only": True,
            "trained_weights_release_artifact_only_after_ml_gates": True,
        },
        "expected_evidence": [
            "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
            "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stdout.txt",
            "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition.stderr.txt",
            "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
            "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
            "docs/benchmarks/runs/20260604T-ml-dataset-manifest.json",
        ],
        "downstream_benchmark_surfaces": {
            "standalone_model_detection": bool(summary["benchmark_standalone_detection_surface_covered"]),
            "agent_onnx_detection": bool(summary["benchmark_agent_onnx_detection_surface_covered"]),
            "tamandua_platform_replay_detection": bool(summary["benchmark_tamandua_detection_surface_covered"]),
            "detection_surface_contract_ready": bool(summary["benchmark_detection_surface_contract_ready"]),
            "next_unproven_requirement": summary["next_unproven_requirement_id"],
            "pending_requirement_count": int(summary["goal_missing_requirements"]),
        },
        "checks": checks,
        "source_status_summary": {
            "ready_for_guarded_execution": ready_for_guarded_execution,
            "publication_decision": publication_decision,
            "blocker_count": len(blockers),
            "failed_authorization_check_count": len(failed_checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["operator_decision"]
    commands = report["commands"]
    safety = report["safety_invariants"]
    source_auth = report["source_auth"]
    transcript_state = report["pre_run_transcript_state"]
    lines = [
        "# ML Next Operator Packet",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Package: `{decision['package_id']}`",
        f"Ready for guarded execution: `{decision['ready_for_guarded_execution']}`",
        f"Authorized for guarded execution: `{decision['authorized_for_guarded_execution']}`",
        f"ML mirror publication decision: `{decision['publication_decision']}`",
        f"Reason: {decision['publication_reason']}",
        "",
        "## Blockers",
        "",
    ]
    if decision["blockers"]:
        lines.extend(f"- `{blocker}`" for blocker in decision["blockers"])
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Source Auth",
            "",
            f"- Route: `{source_auth['selected_route']}`",
            f"- Required env: `{source_auth['env']}`",
            f"- Present: `{source_auth['present']}`",
            f"- Value: `{source_auth['value_redacted']}`",
            f"- Note: {source_auth['operator_note']}",
            "",
            "## Pre-Run Transcript",
            "",
            f"- Pre-execution contract validation: `{transcript_state['pre_execution_contract_validation']}`",
            f"- Acceptance intake contract validation: `{transcript_state['acceptance_intake_contract_validation']}`",
            f"- Valid for manifest publish: `{transcript_state['valid_for_manifest_publish']}`",
            f"- Note: {transcript_state['operator_note']}",
        ]
    )
    if "env_remediation" in commands:
        remediation = commands["env_remediation"]
        lines.extend(
            [
                "",
                "## Env Remediation",
                "",
                "No guarded execution is authorized by this packet.",
                "",
                "```powershell",
                "$env:TAMANDUA_ML_DATA_ROOT = '<external isolated lab data root>'",
                "$env:VIRUSSHARE_API_KEY = '<redacted: isolated lab secret store>'",
                "```",
                "",
                "After setting env/secret, rerun status, VirusShare readiness, and next-gate authorization before setting any acquisition guard.",
                "",
                f"- Rerun status: `{remediation['rerun_status_command']}`",
                f"- Rerun readiness: `{remediation['rerun_readiness_command']}`",
                f"- Rerun authorization: `{remediation['rerun_authorization_command']}`",
                "",
                "Do not run acquisition, manifest publication, training, inference, benchmarks, mirror push, or live service checks from this packet.",
                "",
                "## Safety",
                "",
                f"- VX guard remains unset: `{safety['vx_archive_download_guard_env']}`",
                f"- VX archive download authorized: `{safety['vx_download_authorized_by_this_packet']}`",
                f"- Raw samples in Git: `{safety['raw_samples_allowed_in_git']}`",
                f"- Source mirror policy: code and metadata only = `{safety['source_mirror_code_and_metadata_only']}`",
                "",
                "## Expected Evidence",
                "",
            ]
        )
        lines.extend(f"- `{path}`" for path in report["expected_evidence"])
        lines.extend(["", "## Checks", ""])
        lines.extend(f"- `{check['name']}`: `{check['passed']}`" for check in report["checks"])
        return "\n".join(lines) + "\n"
    cleanup_command = str(commands["guarded_execute"]["guard_cleanup_command"])
    cleanup_lines = [cleanup_command]
    source_uses_virusshare = source_auth["env"] == "VIRUSSHARE_API_KEY"
    if source_uses_virusshare and "VIRUSSHARE_API_KEY" not in cleanup_command:
        cleanup_lines.append("Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue")
    guarded_env_lines = ["$env:TAMANDUA_ML_DATA_ROOT = '<external isolated lab data root>'"]
    if source_uses_virusshare:
        guarded_env_lines.append("$env:VIRUSSHARE_API_KEY = '<redacted: isolated lab secret store>'")
    lines.extend(
        [
            "",
            "## Validation",
            "",
            "```powershell",
            str(commands["validation"]["command"]),
            "```",
            "",
            "## Guarded Execute",
            "",
            "```powershell",
            *guarded_env_lines,
            str(commands["guarded_execute"]["guard_set_command"]),
            str(commands["guarded_execute"]["command"]),
            *cleanup_lines,
            "```",
            "",
            "## Safety",
            "",
            f"- VX guard remains unset: `{safety['vx_archive_download_guard_env']}`",
            f"- VX archive download authorized: `{safety['vx_download_authorized_by_this_packet']}`",
            f"- Raw samples in Git: `{safety['raw_samples_allowed_in_git']}`",
            f"- Source mirror policy: code and metadata only = `{safety['source_mirror_code_and_metadata_only']}`",
            "",
            "## Expected Evidence",
            "",
        ]
    )
    lines.extend(f"- `{path}`" for path in report["expected_evidence"])
    lines.extend(["", "## Checks", ""])
    lines.extend(f"- `{check['name']}`: `{check['passed']}`" for check in report["checks"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization-packet", type=Path, default=DEFAULT_AUTH_PACKET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260621T_ml_next_operator_post_win_template_gate_threading_packet")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, authorization_packet_path=args.authorization_packet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_next_operator_packet={report['operator_decision']['publication_decision']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
