#!/usr/bin/env python3
"""
Check consistency between benchmark unblock queue and validation status.

This is a no-execution consistency probe. It validates existing queue, handoff
consistency, and status artifacts, then verifies that status items still match
the queue and their own summary counters. It does not run launchers, acquisition,
publication, training, inference, benchmarks, or live services.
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
    ML_BENCHMARK_UNBLOCK_HANDOFF_CONSISTENCY_SCHEMA,
    ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA,
    ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_unblock_handoff_consistency,
    validate_ml_benchmark_unblock_queue,
    validate_ml_benchmark_unblock_validation_status,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-queue-post-win-template-gate-threading.json"
DEFAULT_STATUS = DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-post-win-template-gate-threading.json"
DEFAULT_HANDOFF_CONSISTENCY = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-consistency.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")
GOAL_STATUS_FIELDS = [
    "goal_complete",
    "completion_state",
    "goal_required_evidence_total",
    "goal_usable_required_evidence",
    "next_unproven_requirement_id",
    "next_unproven_execute_guard_env",
]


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


def category_counts(items: list[dict[str, Any]], *, resolved: bool) -> dict[str, int]:
    counts = {category: 0 for category in CATEGORY_NAMES}
    for item in items:
        if bool(item.get("resolved")) == resolved:
            category = str(item.get("category", "other"))
            counts[category] = counts.get(category, 0) + 1
    return counts


def read_goal_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not set(GOAL_STATUS_FIELDS).issubset(value):
        return None
    return {field: value[field] for field in GOAL_STATUS_FIELDS}


def build_report(*, report_id: str, queue_path: Path, status_path: Path, handoff_consistency_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        queue_mode = validate_contract(queue_path, ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA, validate_ml_benchmark_unblock_queue)
        queue = load_json(queue_path)
        add_check(checks, "benchmark_unblock_queue_valid", True, f"{queue_path} ({queue_mode})")
    except (ContractError, OSError, ValueError) as exc:
        queue_mode = "failed"
        queue = {"items": [], "summary": {}}
        blockers.append("benchmark_unblock_queue_invalid")
        add_check(checks, "benchmark_unblock_queue_valid", False, str(exc))

    try:
        status_mode = validate_contract(
            status_path,
            ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_SCHEMA,
            validate_ml_benchmark_unblock_validation_status,
        )
        status = load_json(status_path)
        add_check(checks, "benchmark_unblock_validation_status_valid", True, f"{status_path} ({status_mode})")
    except (ContractError, OSError, ValueError) as exc:
        status_mode = "failed"
        status = {"items": [], "summary": {}}
        blockers.append("benchmark_unblock_validation_status_invalid")
        add_check(checks, "benchmark_unblock_validation_status_valid", False, str(exc))

    try:
        handoff_mode = validate_contract(
            handoff_consistency_path,
            ML_BENCHMARK_UNBLOCK_HANDOFF_CONSISTENCY_SCHEMA,
            validate_ml_benchmark_unblock_handoff_consistency,
        )
        handoff_consistency = load_json(handoff_consistency_path)
        add_check(checks, "benchmark_unblock_handoff_consistency_valid", True, f"{handoff_consistency_path} ({handoff_mode})")
    except (ContractError, OSError, ValueError) as exc:
        handoff_mode = "failed"
        handoff_consistency = {"summary": {}}
        blockers.append("benchmark_unblock_handoff_consistency_invalid")
        add_check(checks, "benchmark_unblock_handoff_consistency_valid", False, str(exc))

    status_source = status.get("source", {}) if isinstance(status.get("source"), dict) else {}
    source_queue = status_source.get("benchmark_unblock_queue", "")
    status_source_matches_queue = bool(source_queue) and refs_match(source_queue, queue_path)
    add_check(
        checks,
        "status_source_matches_queue",
        status_source_matches_queue,
        f"status={source_queue} expected={queue_path}",
    )
    if status_by_source_valid := ("benchmark_unblock_validation_status_invalid" not in blockers):
        if not status_source_matches_queue:
            blockers.append("benchmark_unblock_validation_status_queue_source_mismatch")

    source_handoff_consistency = status_source.get("benchmark_unblock_handoff_consistency", "")
    status_source_matches_handoff_consistency = bool(source_handoff_consistency) and refs_match(
        source_handoff_consistency,
        handoff_consistency_path,
    )
    add_check(
        checks,
        "status_source_matches_handoff_consistency",
        status_source_matches_handoff_consistency,
        f"status={source_handoff_consistency} expected={handoff_consistency_path}",
    )
    if status_by_source_valid and not status_source_matches_handoff_consistency:
        blockers.append("benchmark_unblock_validation_status_handoff_consistency_source_mismatch")

    queue_by_id = {str(item["unblock_id"]): item for item in queue.get("items", [])}
    status_by_id = {str(item["unblock_id"]): item for item in status.get("items", [])}
    missing_status_items = sorted(set(queue_by_id).difference(status_by_id))
    stale_status_items = sorted(set(status_by_id).difference(queue_by_id))

    add_check(checks, "all_queue_items_have_status", not missing_status_items, ", ".join(missing_status_items))
    if missing_status_items:
        blockers.append("missing_benchmark_unblock_validation_status_items")
    add_check(checks, "no_stale_status_items", not stale_status_items, ", ".join(stale_status_items))
    if stale_status_items:
        blockers.append("stale_benchmark_unblock_validation_status_items")

    field_mismatches: list[str] = []
    for unblock_id in sorted(set(queue_by_id).intersection(status_by_id)):
        queue_item = queue_by_id[unblock_id]
        status_item = status_by_id[unblock_id]
        for field in ["lane_id", "scope", "parallel_group", "category", "target", "blocker", "priority", "resolution_plan"]:
            if queue_item.get(field) != status_item.get(field):
                field_mismatches.append(f"{unblock_id}:{field}")
    add_check(checks, "status_fields_match_queue", not field_mismatches, ", ".join(field_mismatches))
    if field_mismatches:
        blockers.append("benchmark_unblock_validation_status_field_mismatch")

    status_items = list(status_by_id.values())
    pending_items = [item for item in status_items if not item.get("resolved")]
    pending_by_category = category_counts(status_items, resolved=False)
    resolved_by_category = category_counts(status_items, resolved=True)
    expected_summary = {
        "total_items": len(status_items),
        "resolved": sum(1 for item in status_items if item.get("resolved")),
        "pending": len(pending_items),
        "dependency_pending": sum(1 for item in pending_items if item.get("category") == "dependency"),
        "artifact_pending": sum(1 for item in pending_items if item.get("category") == "artifact"),
        "env_pending": sum(1 for item in pending_items if item.get("category") == "env"),
        "unknown_evidence_targets": sum(
            1 for item in status_items if item.get("category") in {"dependency", "artifact"} and not item.get("evidence_paths")
        ),
        "items_with_resolution_command_exposure": sum(
            1
            for item in status_items
            if isinstance(item.get("resolution_plan"), dict) and item["resolution_plan"].get("command_available") is True
        ),
        "items_without_resolution_command_exposure": sum(
            1
            for item in status_items
            if not (isinstance(item.get("resolution_plan"), dict) and item["resolution_plan"].get("command_available") is True)
        ),
    }
    summary = status.get("summary", {})
    summary_mismatches = [key for key, expected in expected_summary.items() if int(summary.get(key, -1)) != expected]
    for field, expected_counts in {
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
    }.items():
        actual_counts = summary.get(field, {}) if isinstance(summary.get(field), dict) else {}
        if any(int(actual_counts.get(category, -1)) != expected for category, expected in expected_counts.items()):
            summary_mismatches.append(field)
    summary_mismatches = sorted(set(summary_mismatches))
    add_check(checks, "status_summary_matches_items", not summary_mismatches, ", ".join(summary_mismatches))
    if summary_mismatches:
        blockers.append("benchmark_unblock_validation_status_summary_mismatch")

    queue_summary = queue.get("summary", {}) if isinstance(queue.get("summary"), dict) else {}
    queue_source = queue.get("source", {}) if isinstance(queue.get("source"), dict) else {}
    queue_source_summary = (
        queue_source.get("source_status_summary", {}) if isinstance(queue_source.get("source_status_summary"), dict) else {}
    )
    handoff_summary = handoff_consistency.get("summary", {}) if isinstance(handoff_consistency.get("summary"), dict) else {}
    status_source_summary = (
        status_source.get("source_status_summary", {}) if isinstance(status_source.get("source_status_summary"), dict) else {}
    )
    upstream_fields = ("upstream_ready_validation_only", "upstream_blocked")
    upstream_values = {
        field: [
            queue_summary.get(field),
            handoff_summary.get(field),
            summary.get(field),
            status_source_summary.get(field),
        ]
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
        blockers.append("benchmark_unblock_validation_status_upstream_summary_mismatch")

    handoff_source_summary = (
        handoff_consistency.get("source_status_summary", {})
        if isinstance(handoff_consistency.get("source_status_summary"), dict)
        else {}
    )
    queue_goal_snapshot = read_goal_snapshot(queue_source_summary)
    status_goal_snapshot = read_goal_snapshot(status_source_summary)
    handoff_goal_snapshot = read_goal_snapshot(handoff_source_summary)
    goal_snapshot_matches_sources = (
        queue_goal_snapshot is not None
        and queue_goal_snapshot == status_goal_snapshot
        and queue_goal_snapshot == handoff_goal_snapshot
    )
    add_check(
        checks,
        "goal_snapshot_matches_sources",
        goal_snapshot_matches_sources,
        json.dumps(
            {
                "queue": queue_goal_snapshot,
                "status": status_goal_snapshot,
                "handoff_consistency": handoff_goal_snapshot,
            },
            sort_keys=True,
        ),
    )
    if not goal_snapshot_matches_sources:
        blockers.append("benchmark_unblock_validation_status_goal_snapshot_mismatch")

    handoff_missing_handoffs = int(handoff_summary.get("missing_handoffs", 0))
    handoff_stale_handoffs = int(handoff_summary.get("stale_handoffs", 0))
    status_preserves_handoff_coverage = (
        handoff_missing_handoffs == 0
        and handoff_stale_handoffs == 0
        and bool(handoff_consistency.get("consistent")) is True
    )
    add_check(
        checks,
        "status_preserves_handoff_coverage",
        status_preserves_handoff_coverage,
        json.dumps(
            {
                "handoff_consistency": bool(handoff_consistency.get("consistent")),
                "missing_handoffs": handoff_missing_handoffs,
                "stale_handoffs": handoff_stale_handoffs,
            },
            sort_keys=True,
        ),
    )
    if not status_preserves_handoff_coverage:
        blockers.append("benchmark_unblock_validation_status_handoff_coverage_mismatch")

    handoff_validation_commands_preserved = bool(handoff_source_summary.get("validation_commands_preserved"))
    status_handoff_validation_commands_preserved = bool(
        status_source_summary.get("handoff_validation_commands_preserved")
    )
    status_preserves_validation_command_proof = (
        handoff_validation_commands_preserved is True
        and status_handoff_validation_commands_preserved == handoff_validation_commands_preserved
    )
    add_check(
        checks,
        "status_preserves_validation_command_proof",
        status_preserves_validation_command_proof,
        json.dumps(
            {
                "handoff_consistency": handoff_validation_commands_preserved,
                "status": status_handoff_validation_commands_preserved,
            },
            sort_keys=True,
        ),
    )
    if not status_preserves_validation_command_proof:
        blockers.append("benchmark_unblock_validation_command_proof_mismatch")

    contract_packet_fields = (
        "contract_packets_all_validated",
        "contract_packets_validated",
        "next_operator_publication_decision",
        "ml2_ml3_agent_smoke_unblocks_production",
    )
    contract_packet_values = {
        field: [summary.get(field), status_source_summary.get(field)]
        for field in contract_packet_fields
    }
    status_preserves_contract_packet_coverage = (
        summary.get("contract_packets_all_validated") is True
        and status_source_summary.get("contract_packets_all_validated") is True
        and int(summary.get("contract_packets_validated", -1)) == 3
        and int(status_source_summary.get("contract_packets_validated", -1)) == 3
        and summary.get("next_operator_publication_decision") == "hold_do_not_push"
        and status_source_summary.get("next_operator_publication_decision") == "hold_do_not_push"
        and summary.get("ml2_ml3_agent_smoke_unblocks_production") is False
        and status_source_summary.get("ml2_ml3_agent_smoke_unblocks_production") is False
    )
    add_check(
        checks,
        "status_preserves_contract_packet_coverage",
        status_preserves_contract_packet_coverage,
        json.dumps(contract_packet_values, sort_keys=True),
    )
    if not status_preserves_contract_packet_coverage:
        blockers.append("benchmark_unblock_contract_packet_coverage_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): check for check in checks}
    upstream_ready_validation_only = int(summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(summary.get("upstream_blocked", 0))
    source_status_summary = {
        "benchmark_unblock_queue_validation": queue_mode,
        "benchmark_unblock_validation_status_validation": status_mode,
        "benchmark_unblock_handoff_consistency_validation": handoff_mode,
        "queue_validated": queue_mode in {"jsonschema+built-in", "built-in"},
        "status_validated": status_mode in {"jsonschema+built-in", "built-in"},
        "handoff_consistency_validated": handoff_mode in {"jsonschema+built-in", "built-in"},
        "status_source_matches_queue": check_by_name.get("status_source_matches_queue", {}).get("passed") is True,
        "status_source_matches_handoff_consistency": check_by_name.get(
            "status_source_matches_handoff_consistency", {}
        ).get("passed") is True,
        "all_queue_items_have_status": check_by_name.get("all_queue_items_have_status", {}).get("passed") is True,
        "no_stale_status_items": check_by_name.get("no_stale_status_items", {}).get("passed") is True,
        "status_fields_match_queue": check_by_name.get("status_fields_match_queue", {}).get("passed") is True,
        "status_summary_matches_items": check_by_name.get("status_summary_matches_items", {}).get("passed") is True,
        "upstream_summary_matches": check_by_name.get("upstream_summary_matches", {}).get("passed") is True,
        "goal_snapshot_matches_sources": check_by_name.get("goal_snapshot_matches_sources", {}).get("passed") is True,
        "status_preserves_handoff_coverage": check_by_name.get(
            "status_preserves_handoff_coverage", {}
        ).get("passed") is True,
        "status_preserves_validation_command_proof": check_by_name.get(
            "status_preserves_validation_command_proof", {}
        ).get("passed") is True,
        "status_preserves_contract_packet_coverage": check_by_name.get(
            "status_preserves_contract_packet_coverage", {}
        ).get("passed") is True,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"]),
        "failed_checks": sum(1 for check in checks if not check["passed"]),
        "blocker_count": len(blockers),
        "queue_items": len(queue_by_id),
        "status_items": len(status_by_id),
        "missing_status_items": len(missing_status_items),
        "stale_status_items": len(stale_status_items),
        "field_mismatches": len(field_mismatches),
        "summary_mismatches": len(summary_mismatches),
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "contract_packets_all_validated": bool(summary.get("contract_packets_all_validated", False)),
        "contract_packets_validated": int(summary.get("contract_packets_validated", 0)),
        "next_operator_publication_decision": str(summary.get("next_operator_publication_decision", "unknown")),
        "ml2_ml3_agent_smoke_unblocks_production": bool(
            summary.get("ml2_ml3_agent_smoke_unblocks_production", True)
        ),
        "missing_handoffs": handoff_missing_handoffs,
        "stale_handoffs": handoff_stale_handoffs,
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "goal_complete": bool((queue_goal_snapshot or {}).get("goal_complete", False)),
        "completion_state": str((queue_goal_snapshot or {}).get("completion_state", "unknown")),
        "goal_usable_required_evidence": int((queue_goal_snapshot or {}).get("goal_usable_required_evidence", 0)),
        "goal_required_evidence_total": int((queue_goal_snapshot or {}).get("goal_required_evidence_total", 0)),
        "next_unproven_requirement_id": str((queue_goal_snapshot or {}).get("next_unproven_requirement_id", "unknown")),
        "next_unproven_execute_guard_env": str(
            (queue_goal_snapshot or {}).get("next_unproven_execute_guard_env", "unknown")
        ),
        "consistent": consistent,
    }
    return {
        "api_version": "tamandua.io/ml-benchmark-unblock-validation-status-consistency/v1",
        "kind": "MLBenchmarkUnblockValidationStatusConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-unblock-validation-status-consistency",
            "claim_boundary": (
                "No-execution ML benchmark unblock validation status consistency probe only. Does not run "
                "launchers, commands, acquisition, training, inference, publication, benchmarks, or live services."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "benchmark_unblock_queue": str(queue_path),
            "benchmark_unblock_validation_status": str(status_path),
            "benchmark_unblock_handoff_consistency": str(handoff_consistency_path),
        },
        "summary": {
            "queue_items": len(queue_by_id),
            "status_items": len(status_by_id),
            "missing_status_items": len(missing_status_items),
            "stale_status_items": len(stale_status_items),
            "field_mismatches": len(field_mismatches),
            "summary_mismatches": len(summary_mismatches),
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "contract_packets_all_validated": bool(summary.get("contract_packets_all_validated", False)),
            "contract_packets_validated": int(summary.get("contract_packets_validated", 0)),
            "next_operator_publication_decision": str(summary.get("next_operator_publication_decision", "unknown")),
            "ml2_ml3_agent_smoke_unblocks_production": bool(
                summary.get("ml2_ml3_agent_smoke_unblocks_production", True)
            ),
            "missing_handoffs": handoff_missing_handoffs,
            "stale_handoffs": handoff_stale_handoffs,
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "goal_complete": bool((queue_goal_snapshot or {}).get("goal_complete", False)),
            "completion_state": str((queue_goal_snapshot or {}).get("completion_state", "unknown")),
            "goal_usable_required_evidence": int((queue_goal_snapshot or {}).get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int((queue_goal_snapshot or {}).get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str((queue_goal_snapshot or {}).get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(
                (queue_goal_snapshot or {}).get("next_unproven_execute_guard_env", "unknown")
            ),
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Unblock Validation Status Consistency",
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
    parser.add_argument("--benchmark-unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--benchmark-unblock-validation-status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--benchmark-unblock-handoff-consistency", type=Path, default=DEFAULT_HANDOFF_CONSISTENCY)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-consistency-post-win-template-gate-threading.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-consistency-post-win-template-gate-threading.md",
    )
    parser.add_argument("--report-id", default="20260621T_ml_benchmark_unblock_validation_status_consistency_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        queue_path=args.benchmark_unblock_queue,
        status_path=args.benchmark_unblock_validation_status,
        handoff_consistency_path=args.benchmark_unblock_handoff_consistency,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_unblock_validation_status_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
