#!/usr/bin/env python3
"""
Audit whether the ML benchmark critical path is fully actionable.

This is a no-execution audit. It validates coordination artifacts and checks
that every queue item and critical-path handoff has a validation-only resolution
command. It does not run launchers, set env vars, execute guards, acquire data,
train, infer, benchmark, or contact services.
"""

from __future__ import annotations

import argparse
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
    ML_BENCHMARK_CRITICAL_PATH_HANDOFF_BUNDLE_SCHEMA,
    ML_BENCHMARK_CRITICAL_PATH_HANDOFF_CONSISTENCY_SCHEMA,
    ML_BENCHMARK_CRITICAL_PATH_SCHEMA,
    ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_critical_path,
    validate_ml_benchmark_critical_path_handoff_bundle,
    validate_ml_benchmark_critical_path_handoff_consistency,
    validate_ml_benchmark_unblock_queue,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_CRITICAL_PATH = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json"
DEFAULT_HANDOFF_BUNDLE = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-bundle.json"
DEFAULT_HANDOFF_CONSISTENCY = (
    DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-consistency.json"
)
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.md"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def all_validation_only(commands: list[str]) -> bool:
    return all("-Execute" not in command for command in commands)


def goal_snapshot_from_queue_and_critical(queue: dict[str, Any], critical: dict[str, Any]) -> dict[str, Any]:
    queue_summary = queue.get("source", {}).get("source_status_summary", {})
    critical_summary = critical.get("source", {}).get("source_status_summary", {})
    if not isinstance(queue_summary, dict) or not isinstance(critical_summary, dict):
        raise ValueError("benchmark actionability sources must expose source_status_summary objects")
    fields = [
        "goal_complete",
        "completion_state",
        "goal_missing_requirements",
        "goal_required_evidence_total",
        "goal_present_required_evidence",
        "goal_usable_required_evidence",
        "goal_missing_required_evidence",
        "goal_unusable_present_required_evidence",
        "next_unproven_requirement_id",
        "next_unproven_requirement_phase",
        "next_unproven_execute_guard_env",
    ]
    for field in fields:
        if queue_summary[field] != critical_summary[field]:
            raise ValueError(f"benchmark actionability goal snapshot mismatch: {field}")
    return {
        "goal_complete": bool(queue_summary["goal_complete"]),
        "completion_state": str(queue_summary["completion_state"]),
        "goal_missing_requirements": int(queue_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(queue_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(queue_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(queue_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(queue_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(queue_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(queue_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(queue_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(queue_summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": queue_summary["missing_requirement_ids"],
        "evidence_status_summary": queue_summary["evidence_status_summary"],
        "next_unproven_requirement": queue_summary["next_unproven_requirement"],
    }


def build_report(
    *,
    report_id: str,
    queue_path: Path,
    critical_path: Path,
    handoff_bundle: Path,
    handoff_consistency: Path,
) -> dict[str, Any]:
    queue_mode = validate_contract(queue_path, ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA, validate_ml_benchmark_unblock_queue)
    critical_mode = validate_contract(critical_path, ML_BENCHMARK_CRITICAL_PATH_SCHEMA, validate_ml_benchmark_critical_path)
    bundle_mode = validate_contract(
        handoff_bundle,
        ML_BENCHMARK_CRITICAL_PATH_HANDOFF_BUNDLE_SCHEMA,
        validate_ml_benchmark_critical_path_handoff_bundle,
    )
    consistency_mode = validate_contract(
        handoff_consistency,
        ML_BENCHMARK_CRITICAL_PATH_HANDOFF_CONSISTENCY_SCHEMA,
        validate_ml_benchmark_critical_path_handoff_consistency,
    )
    queue = load_json(queue_path)
    critical = load_json(critical_path)
    bundle = load_json(handoff_bundle)
    consistency = load_json(handoff_consistency)
    goal_snapshot = goal_snapshot_from_queue_and_critical(queue, critical)

    queue_items = queue["items"]
    queue_command_items = [item for item in queue_items if item["resolution_plan"]["command_available"] is True]
    steps = critical["critical_path"]
    command_steps = [step for step in steps if int(step["resolution_command_available_count"]) > 0]
    handoff_files = bundle["handoff_files"]
    command_handoffs = [item for item in handoff_files if int(item["resolution_command_available_count"]) > 0]
    validation_commands = [str(item["validation_command"]) for item in handoff_files]
    resolution_plans = [plan for item in handoff_files for plan in item.get("resolution_plans", [])]
    env_plans = [
        plan
        for plan in resolution_plans
        if plan.get("kind") in {"ml4_api_key_env_validation", "ml6_training_cutoff_env_validation"}
    ]
    api_key_plan = next((plan for plan in env_plans if plan.get("kind") == "ml4_api_key_env_validation"), None)
    cutoff_plan = next((plan for plan in env_plans if plan.get("kind") == "ml6_training_cutoff_env_validation"), None)
    api_key_command = str(api_key_plan.get("validation_command", "")) if api_key_plan else ""
    cutoff_command = str(cutoff_plan.get("validation_command", "")) if cutoff_plan else ""
    evidence_usable = int(critical["summary"]["evidence_usable_for_goal"]) + int(bundle["summary"]["evidence_usable_for_goal"])
    detection_surface_contract = {
        "standalone_detection_surface_covered": bool(critical["summary"]["standalone_detection_surface_covered"]),
        "agent_onnx_detection_surface_covered": bool(critical["summary"]["agent_onnx_detection_surface_covered"]),
        "tamandua_detection_surface_covered": bool(critical["summary"]["tamandua_detection_surface_covered"]),
        "benchmark_detection_surface_contract_ready": bool(
            critical["summary"]["benchmark_detection_surface_contract_ready"]
        ),
    }

    checks = [
        check(
            "queue_all_items_have_resolution_command",
            len(queue_command_items) == len(queue_items),
            f"{len(queue_command_items)}/{len(queue_items)} queue items expose commands",
        ),
        check(
            "critical_path_all_steps_have_resolution_command",
            len(command_steps) == len(steps),
            f"{len(command_steps)}/{len(steps)} critical steps expose commands",
        ),
        check(
            "handoff_all_files_have_resolution_command",
            len(command_handoffs) == len(handoff_files),
            f"{len(command_handoffs)}/{len(handoff_files)} handoff files expose commands",
        ),
        check(
            "handoff_validation_commands_are_validation_only",
            all_validation_only(validation_commands),
            f"{len(validation_commands)} validation commands inspected",
        ),
        check(
            "critical_handoff_consistency_passed",
            consistency.get("consistent") is True,
            "critical path handoff consistency artifact is pass",
        ),
        check(
            "env_validation_commands_present",
            len(env_plans) == 2,
            f"{len(env_plans)}/2 env validation commands present",
        ),
        check(
            "api_key_validation_redacts_secret",
            "value redacted" in api_key_command and "Write-Host $value" not in api_key_command,
            "TAMANDUA_ML_API_KEY command redacts value",
        ),
        check(
            "training_cutoff_validation_parses_iso8601",
            "DateTimeOffset" in cutoff_command and "TAMANDUA_ML_TRAINING_CUTOFF" in cutoff_command,
            "TAMANDUA_ML_TRAINING_CUTOFF command parses timestamp",
        ),
        check(
            "no_goal_evidence_claimed",
            evidence_usable == 0,
            f"usable evidence across critical path and handoffs={evidence_usable}",
        ),
        check(
            "benchmark_detection_surface_contract_ready",
            detection_surface_contract["benchmark_detection_surface_contract_ready"],
            "critical path covers standalone, agent ONNX, and Tamandua benchmark surfaces",
        ),
    ]
    failed = [item for item in checks if not item["passed"]]
    guarded_execute_commands = sum(1 for plan in resolution_plans if plan.get("execute_command"))
    non_guarded_commands = sum(1 for plan in resolution_plans if plan.get("command_available") is True and not plan.get("execute_command"))
    summary = {
        "queue_items": len(queue_items),
        "queue_items_with_resolution_command": len(queue_command_items),
        "queue_items_without_resolution_command": len(queue_items) - len(queue_command_items),
        "critical_path_steps": len(steps),
        "critical_path_steps_with_resolution_command": len(command_steps),
        "critical_path_steps_without_resolution_command": len(steps) - len(command_steps),
        "handoff_files": len(handoff_files),
        "handoff_files_with_resolution_command": len(command_handoffs),
        "validation_command_count": len(validation_commands),
        "validation_commands_are_validation_only": all_validation_only(validation_commands),
        "guarded_execute_commands_exposed": guarded_execute_commands,
        "non_guarded_resolution_commands": non_guarded_commands,
        "env_validation_commands": len(env_plans),
        "env_validation_commands_redacted": "value redacted" in api_key_command and "Write-Host $value" not in api_key_command,
        "env_validation_commands_parse_cutoff": "DateTimeOffset" in cutoff_command,
        "evidence_usable_for_goal": evidence_usable,
        **detection_surface_contract,
        "actionability_gap_count": len(failed),
        "check_count": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": len(failed),
        "goal_complete": goal_snapshot["goal_complete"],
        "completion_state": goal_snapshot["completion_state"],
        "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
        "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
        "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
        "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
    }
    return {
        "api_version": "tamandua.io/ml-benchmark-actionability-audit/v1",
        "kind": "MLBenchmarkActionabilityAudit",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-actionability-audit",
            "claim_boundary": (
                "No-execution actionability audit only. It verifies validation-only command exposure and "
                "does not run launchers, set env vars, execute guards, acquire data, train, infer, benchmark, or contact services."
            ),
        },
        "actionable": not failed,
        "source": {
            "benchmark_unblock_queue": str(queue_path),
            "benchmark_unblock_queue_validation": queue_mode,
            "benchmark_critical_path": str(critical_path),
            "benchmark_critical_path_validation": critical_mode,
            "benchmark_critical_path_handoff_bundle": str(handoff_bundle),
            "benchmark_critical_path_handoff_bundle_validation": bundle_mode,
            "benchmark_critical_path_handoff_consistency": str(handoff_consistency),
            "benchmark_critical_path_handoff_consistency_validation": consistency_mode,
            "source_status_summary": {**goal_snapshot, **detection_surface_contract},
        },
        "summary": summary,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Actionability Audit",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Actionable: `{report['actionable']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for item in report["checks"]:
        lines.append(f"- `{item['name']}` passed=`{item['passed']}`: {item['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-unblock-queue", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-queue-post-win-template-gate-threading.json")
    parser.add_argument("--critical-path", type=Path, default=DEFAULT_CRITICAL_PATH)
    parser.add_argument("--handoff-bundle", type=Path, default=DEFAULT_HANDOFF_BUNDLE)
    parser.add_argument("--handoff-consistency", type=Path, default=DEFAULT_HANDOFF_CONSISTENCY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260620T2035Z_ml_benchmark_actionability_audit_contract_packets")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            queue_path=args.benchmark_unblock_queue,
            critical_path=args.critical_path,
            handoff_bundle=args.handoff_bundle,
            handoff_consistency=args.handoff_consistency,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_actionability_audit=actionable:{report['actionable']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
