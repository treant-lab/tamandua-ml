#!/usr/bin/env python3
"""
Check consistency between benchmark critical path and per-step handoff bundle.

This no-execution probe validates existing artifacts and reads Markdown handoff
files. It does not run launchers, acquisition, publication, training,
inference, benchmarks, or live services.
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
    ML_BENCHMARK_CRITICAL_PATH_HANDOFF_BUNDLE_SCHEMA,
    ML_BENCHMARK_CRITICAL_PATH_SCHEMA,
    ContractError,
    resolve_report_path,
    validate_contract,
    validate_ml_benchmark_critical_path,
    validate_ml_benchmark_critical_path_handoff_bundle,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_CRITICAL_PATH = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-bundle.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def normalize_ref(path: Path | str) -> Path:
    value = Path(str(path))
    if not value.is_absolute():
        value = ROOT / value
    return value.expanduser().resolve()


def refs_match(left: Path | str, right: Path | str) -> bool:
    return normalize_ref(left) == normalize_ref(right)


def command_sha256(command: str) -> str:
    return hashlib.sha256(command.encode("utf-8")).hexdigest()


def read_category_counts(summary: dict[str, Any], field: str) -> dict[str, int]:
    values = summary.get(field, {}) if isinstance(summary.get(field), dict) else {}
    return {category: int(values.get(category, 0)) for category in CATEGORY_NAMES}


def goal_snapshot_from_path_and_bundle(path_report: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    path_summary = path_report.get("source", {}).get("source_status_summary", {})
    bundle_summary = bundle.get("source", {}).get("source_critical_path_summary", {})
    if not isinstance(path_summary, dict) or not isinstance(bundle_summary, dict):
        raise ValueError("critical path consistency sources must expose goal summaries")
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
        if field not in path_summary or field not in bundle_summary:
            raise ValueError(f"critical path handoff goal snapshot missing: {field}")
        if path_summary[field] != bundle_summary[field]:
            raise ValueError(f"critical path handoff goal snapshot mismatch: {field}")
    return {
        "goal_complete": bool(path_summary["goal_complete"]),
        "completion_state": str(path_summary["completion_state"]),
        "goal_missing_requirements": int(path_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(path_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(path_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(path_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(path_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(path_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(path_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(path_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(path_summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": path_summary["missing_requirement_ids"],
        "evidence_status_summary": path_summary["evidence_status_summary"],
        "next_unproven_requirement": path_summary["next_unproven_requirement"],
    }


def build_report(*, report_id: str, critical_path: Path, bundle_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        path_mode = validate_contract(critical_path, ML_BENCHMARK_CRITICAL_PATH_SCHEMA, validate_ml_benchmark_critical_path)
        path_report = load_json(critical_path)
        add_check(checks, "benchmark_critical_path_valid", True, f"{critical_path} ({path_mode})")
    except (ContractError, OSError, ValueError) as exc:
        path_mode = "failed"
        path_report = {"critical_path": []}
        blockers.append("benchmark_critical_path_invalid")
        add_check(checks, "benchmark_critical_path_valid", False, str(exc))

    try:
        bundle_mode = validate_contract(
            bundle_path,
            ML_BENCHMARK_CRITICAL_PATH_HANDOFF_BUNDLE_SCHEMA,
            validate_ml_benchmark_critical_path_handoff_bundle,
        )
        bundle = load_json(bundle_path)
        add_check(checks, "benchmark_critical_path_handoff_bundle_valid", True, f"{bundle_path} ({bundle_mode})")
    except (ContractError, OSError, ValueError) as exc:
        bundle_mode = "failed"
        bundle = {"handoff_files": []}
        blockers.append("benchmark_critical_path_handoff_bundle_invalid")
        add_check(checks, "benchmark_critical_path_handoff_bundle_valid", False, str(exc))

    path_by_step = {int(step["step"]): step for step in path_report.get("critical_path", [])}
    bundle_by_step = {int(item["step"]): item for item in bundle.get("handoff_files", [])}
    bundle_source = bundle.get("source", {}) if isinstance(bundle.get("source"), dict) else {}
    bundle_source_matches_critical_path = refs_match(
        bundle_source.get("benchmark_critical_path", ""),
        critical_path,
    )
    add_check(
        checks,
        "bundle_source_matches_critical_path",
        bundle_source_matches_critical_path,
        str(bundle_source.get("benchmark_critical_path", "")),
    )
    if not bundle_source_matches_critical_path:
        blockers.append("critical_path_handoff_bundle_source_mismatch")

    path_steps = set(path_by_step)
    bundle_steps = set(bundle_by_step)
    missing_handoffs = sorted(path_steps.difference(bundle_steps))
    stale_handoffs = sorted(bundle_steps.difference(path_steps))

    add_check(checks, "all_critical_steps_have_handoffs", not missing_handoffs, ", ".join(str(step) for step in missing_handoffs))
    if missing_handoffs:
        blockers.append("missing_critical_path_handoff_files")
    add_check(checks, "no_stale_critical_handoffs", not stale_handoffs, ", ".join(str(step) for step in stale_handoffs))
    if stale_handoffs:
        blockers.append("stale_critical_path_handoff_files")

    field_mismatches: list[str] = []
    evidence_mismatches: list[str] = []
    command_hash_mismatches: list[str] = []
    content_mismatches: list[str] = []
    category_mismatches: list[str] = []
    manifest_parent = bundle_path.parent
    for step_number in sorted(path_steps.intersection(bundle_steps)):
        step = path_by_step[step_number]
        item = bundle_by_step[step_number]
        for field in ["phase", "target", "category"]:
            if step[field] != item[field]:
                field_mismatches.append(f"{step_number}:{field}")
                if field == "category":
                    category_mismatches.append(str(step_number))
        if sorted(step["pending_item_ids"]) != sorted(item["pending_item_ids"]):
            field_mismatches.append(f"{step_number}:pending_item_ids")
        if sorted(step["impacted_lanes"]) != sorted(item["impacted_lanes"]):
            field_mismatches.append(f"{step_number}:impacted_lanes")
        if step.get("evidence_items", []) != item.get("evidence_items", []):
            evidence_mismatches.append(f"{step_number}:evidence_items")
        if int(step.get("evidence_item_count", 0)) != int(item.get("evidence_item_count", 0)):
            evidence_mismatches.append(f"{step_number}:evidence_item_count")
        if int(step.get("evidence_usable_for_goal", 0)) != int(item.get("evidence_usable_for_goal", 0)):
            evidence_mismatches.append(f"{step_number}:evidence_usable_for_goal")
        if step.get("resolution_plans", []) != item.get("resolution_plans", []):
            field_mismatches.append(f"{step_number}:resolution_plans")
        if int(step.get("resolution_plan_count", 0)) != int(item.get("resolution_plan_count", 0)):
            field_mismatches.append(f"{step_number}:resolution_plan_count")
        if int(step.get("resolution_command_available_count", 0)) != int(item.get("resolution_command_available_count", 0)):
            field_mismatches.append(f"{step_number}:resolution_command_available_count")
        expected_command_sha = command_sha256(str(item["validation_command"]))
        if str(item.get("validation_command_sha256", "")) != expected_command_sha:
            command_hash_mismatches.append(f"{step_number}:validation_command_sha256")

        handoff_path = resolve_report_path(str(item["path"]), manifest_parent)
        if not handoff_path.exists():
            content_mismatches.append(f"{step_number}:missing_file")
            continue
        content = handoff_path.read_text(encoding="utf-8")
        required_fragments = [
            f"Critical Step {step_number}",
            str(step["phase"]),
            str(step["target"]),
            str(step["why_now"]),
            str(item["expected_evidence"]),
            str(item["validation_command"]),
            expected_command_sha,
            "No-execution critical-path handoff",
            "## Evidence Status",
            "## Resolution Plan",
        ]
        for plan in step.get("resolution_plans", []):
            required_fragments.append(str(plan["operator_note"]))
            if plan.get("validation_command"):
                required_fragments.append(str(plan["validation_command"]))
        required_fragments.extend(str(value) for value in step["pending_item_ids"])
        required_fragments.extend(str(value) for value in step["impacted_lanes"])
        missing_fragments = [fragment for fragment in required_fragments if fragment not in content]
        if missing_fragments:
            content_mismatches.append(f"{step_number}:{','.join(missing_fragments)}")

    add_check(checks, "handoff_fields_match_critical_path", not field_mismatches, ", ".join(field_mismatches))
    if field_mismatches:
        blockers.append("critical_path_handoff_field_mismatch")
    add_check(checks, "handoff_evidence_items_match_critical_path", not evidence_mismatches, ", ".join(evidence_mismatches))
    if evidence_mismatches:
        blockers.append("critical_path_handoff_evidence_mismatch")
    add_check(
        checks,
        "validation_command_hashes_match",
        not command_hash_mismatches,
        ", ".join(command_hash_mismatches),
    )
    if command_hash_mismatches:
        blockers.append("critical_path_handoff_command_hash_mismatch")
    add_check(checks, "handoff_markdown_matches_manifest", not content_mismatches, ", ".join(content_mismatches))
    if content_mismatches:
        blockers.append("critical_path_handoff_content_mismatch")

    path_summary = path_report.get("summary", {}) if isinstance(path_report.get("summary"), dict) else {}
    bundle_summary = bundle.get("summary", {}) if isinstance(bundle.get("summary"), dict) else {}
    try:
        goal_snapshot = goal_snapshot_from_path_and_bundle(path_report, bundle)
        add_check(checks, "goal_snapshot_matches_sources", True, "critical path and handoff bundle goal snapshots match")
    except ValueError as exc:
        blockers.append("critical_path_handoff_goal_snapshot_mismatch")
        add_check(checks, "goal_snapshot_matches_sources", False, str(exc))
        source_goal = path_report.get("source", {}).get("source_status_summary", {})
        if not isinstance(source_goal, dict):
            source_goal = {}
        goal_snapshot = {
            "goal_complete": bool(source_goal.get("goal_complete", False)),
            "completion_state": str(source_goal.get("completion_state", "not_executed")),
            "goal_missing_requirements": int(source_goal.get("goal_missing_requirements", 9)),
            "goal_required_evidence_total": int(source_goal.get("goal_required_evidence_total", 0)),
            "goal_present_required_evidence": int(source_goal.get("goal_present_required_evidence", 0)),
            "goal_usable_required_evidence": int(source_goal.get("goal_usable_required_evidence", 0)),
            "goal_missing_required_evidence": int(source_goal.get("goal_missing_required_evidence", 0)),
            "goal_unusable_present_required_evidence": int(source_goal.get("goal_unusable_present_required_evidence", 0)),
            "next_unproven_requirement_id": str(source_goal.get("next_unproven_requirement_id", "wave1_governed_acquisition")),
            "next_unproven_requirement_phase": str(source_goal.get("next_unproven_requirement_phase", "01-wave1-manifest-publication")),
            "next_unproven_execute_guard_env": str(source_goal.get("next_unproven_execute_guard_env", "TAMANDUA_ALLOW_ML_REAL_ACQUISITION")),
            "missing_requirement_ids": source_goal.get("missing_requirement_ids", []),
            "evidence_status_summary": source_goal.get("evidence_status_summary", {}),
            "next_unproven_requirement": source_goal.get("next_unproven_requirement", {}),
        }
    pending_by_category = read_category_counts(path_summary, "pending_by_category")
    resolved_by_category = read_category_counts(path_summary, "resolved_by_category")
    bundle_pending_by_category = read_category_counts(bundle_summary, "pending_by_category")
    bundle_resolved_by_category = read_category_counts(bundle_summary, "resolved_by_category")
    category_rollups_match = (
        pending_by_category == bundle_pending_by_category and resolved_by_category == bundle_resolved_by_category
    )
    add_check(
        checks,
        "category_rollups_match",
        category_rollups_match,
        f"critical_path_pending={pending_by_category} bundle_pending={bundle_pending_by_category}",
    )
    if not category_rollups_match:
        blockers.append("critical_path_handoff_category_rollup_mismatch")

    upstream_fields = ("upstream_ready_validation_only", "upstream_blocked")
    upstream_values = {
        field: [path_summary.get(field), bundle_summary.get(field)]
        for field in upstream_fields
    }
    upstream_mismatches = [
        field
        for field, values in upstream_values.items()
        if any(value is None for value in values) or len({int(value) for value in values}) != 1
    ]
    upstream_summary_matches = not upstream_mismatches
    add_check(
        checks,
        "upstream_summary_matches",
        upstream_summary_matches,
        "; ".join(f"{field}={values}" for field, values in upstream_values.items()),
    )
    if upstream_mismatches:
        blockers.append("critical_path_handoff_upstream_summary_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): check for check in checks}
    upstream_ready_validation_only = int(path_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(path_summary.get("upstream_blocked", 0))
    path_evidence_usable_for_goal = int(path_summary.get("evidence_usable_for_goal", 0))
    bundle_evidence_usable_for_goal = int(bundle_summary.get("evidence_usable_for_goal", 0))
    source_status_summary = {
        "benchmark_critical_path_validation": path_mode,
        "benchmark_critical_path_handoff_bundle_validation": bundle_mode,
        "critical_path_validated": path_mode in {"jsonschema+built-in", "built-in"},
        "handoff_bundle_validated": bundle_mode in {"jsonschema+built-in", "built-in"},
        "bundle_source_matches_critical_path": check_by_name.get("bundle_source_matches_critical_path", {}).get("passed") is True,
        "all_critical_steps_have_handoffs": check_by_name.get("all_critical_steps_have_handoffs", {}).get("passed") is True,
        "no_stale_critical_handoffs": check_by_name.get("no_stale_critical_handoffs", {}).get("passed") is True,
        "handoff_fields_match_critical_path": check_by_name.get("handoff_fields_match_critical_path", {}).get("passed") is True,
        "handoff_evidence_items_match_critical_path": check_by_name.get("handoff_evidence_items_match_critical_path", {}).get("passed") is True,
        "validation_command_hashes_match": check_by_name.get("validation_command_hashes_match", {}).get("passed") is True,
        "handoff_markdown_matches_manifest": check_by_name.get("handoff_markdown_matches_manifest", {}).get("passed") is True,
        "category_rollups_match": check_by_name.get("category_rollups_match", {}).get("passed") is True,
        "upstream_summary_matches": check_by_name.get("upstream_summary_matches", {}).get("passed") is True,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"]),
        "failed_checks": sum(1 for check in checks if not check["passed"]),
        "blocker_count": len(blockers),
        "critical_path_steps": len(path_steps),
        "handoff_files": len(bundle_steps),
        "source_mismatches": 0 if bundle_source_matches_critical_path else 1,
        "missing_handoffs": len(missing_handoffs),
        "stale_handoffs": len(stale_handoffs),
        "field_mismatches": len(field_mismatches),
        "evidence_mismatches": len(evidence_mismatches),
        "command_hash_mismatches": len(command_hash_mismatches),
        "category_mismatches": len(category_mismatches),
        "content_mismatches": len(content_mismatches),
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "critical_path_evidence_usable_for_goal": path_evidence_usable_for_goal,
        "handoff_evidence_usable_for_goal": bundle_evidence_usable_for_goal,
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "consistent": consistent,
        **goal_snapshot,
    }
    return {
        "api_version": "tamandua.io/ml-benchmark-critical-path-handoff-consistency/v1",
        "kind": "MLBenchmarkCriticalPathHandoffConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-critical-path-handoff-consistency",
            "claim_boundary": (
                "No-execution ML benchmark critical path handoff consistency probe only. Does not run "
                "launchers, acquisition, publication, training, inference, benchmarks, or live services."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "benchmark_critical_path": str(critical_path),
            "benchmark_critical_path_handoff_bundle": str(bundle_path),
        },
        "summary": {
            "critical_path_steps": len(path_steps),
            "handoff_files": len(bundle_steps),
            "source_mismatches": 0 if bundle_source_matches_critical_path else 1,
            "missing_handoffs": len(missing_handoffs),
            "stale_handoffs": len(stale_handoffs),
            "field_mismatches": len(field_mismatches),
            "evidence_mismatches": len(evidence_mismatches),
            "command_hash_mismatches": len(command_hash_mismatches),
            "category_mismatches": len(category_mismatches),
            "content_mismatches": len(content_mismatches),
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "critical_path_evidence_usable_for_goal": path_evidence_usable_for_goal,
            "handoff_evidence_usable_for_goal": bundle_evidence_usable_for_goal,
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "goal_complete": goal_snapshot["goal_complete"],
            "completion_state": goal_snapshot["completion_state"],
            "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
            "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
            "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Critical Path Handoff Consistency",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Consistent: `{report['consistent']}`",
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
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Blockers", ""])
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critical-path", type=Path, default=DEFAULT_CRITICAL_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-consistency.md")
    parser.add_argument("--report-id", default="20260621T_ml_benchmark_critical_path_post_onnx_runtime_handoff_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, critical_path=args.critical_path, bundle_path=args.bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_critical_path_handoff_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
