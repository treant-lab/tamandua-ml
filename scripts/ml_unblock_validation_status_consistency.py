#!/usr/bin/env python3
"""
Check consistency between the ML unblock queue, validation status, and platform audit.

This no-execution probe validates existing artifacts and verifies that active
readiness blockers reported by the unblock validation status match the current
platform readiness audit.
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
    ML_PLATFORM_READINESS_AUDIT_SCHEMA,
    ML_UNBLOCK_QUEUE_SCHEMA,
    ML_UNBLOCK_VALIDATION_STATUS_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_platform_readiness_audit,
    validate_ml_unblock_queue,
    validate_ml_unblock_validation_status,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260604T-ml-unblock-queue.json"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-unblock-validation-status.json"
DEFAULT_PLATFORM_AUDIT = DEFAULT_RUNS / "20260604T-ml-platform-readiness-audit.json"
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


def category_counts(value: Any) -> dict[str, int]:
    source = value if isinstance(value, dict) else {}
    return {category: int(source.get(category, 0)) for category in ["dependency", "artifact", "env", "other"]}


def read_goal_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not set(GOAL_STATUS_FIELDS).issubset(value):
        return None
    return {field: value[field] for field in GOAL_STATUS_FIELDS}


def build_report(*, report_id: str, queue_path: Path, status_path: Path, platform_audit_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        queue_mode = validate_contract(queue_path, ML_UNBLOCK_QUEUE_SCHEMA, validate_ml_unblock_queue)
        queue = load_json(queue_path)
        add_check(checks, "unblock_queue_valid", True, f"{queue_path} ({queue_mode})")
    except (ContractError, OSError, ValueError) as exc:
        queue = {"items": []}
        blockers.append("unblock_queue_invalid")
        add_check(checks, "unblock_queue_valid", False, str(exc))

    try:
        status_mode = validate_contract(status_path, ML_UNBLOCK_VALIDATION_STATUS_SCHEMA, validate_ml_unblock_validation_status)
        status = load_json(status_path)
        add_check(checks, "unblock_validation_status_valid", True, f"{status_path} ({status_mode})")
    except (ContractError, OSError, ValueError) as exc:
        status = {"items": []}
        blockers.append("unblock_validation_status_invalid")
        add_check(checks, "unblock_validation_status_valid", False, str(exc))

    try:
        audit_mode = validate_contract(
            platform_audit_path,
            ML_PLATFORM_READINESS_AUDIT_SCHEMA,
            validate_ml_platform_readiness_audit,
        )
        platform_audit = load_json(platform_audit_path)
        add_check(checks, "platform_readiness_audit_valid", True, f"{platform_audit_path} ({audit_mode})")
    except (ContractError, OSError, ValueError) as exc:
        platform_audit = {"blockers": []}
        blockers.append("platform_readiness_audit_invalid")
        add_check(checks, "platform_readiness_audit_valid", False, str(exc))

    queue_by_id = {str(item["unblock_id"]): item for item in queue.get("items", [])}
    status_by_id = {str(item["unblock_id"]): item for item in status.get("items", [])}
    status_source = status.get("source", {}) if isinstance(status.get("source"), dict) else {}
    status_summary = status.get("summary", {}) if isinstance(status.get("summary"), dict) else {}
    queue_summary = queue.get("summary", {}) if isinstance(queue.get("summary"), dict) else {}
    pending_by_category = category_counts(status_summary.get("pending_by_category", {}))
    resolved_by_category = category_counts(status_summary.get("resolved_by_category", {}))
    status_source_matches_queue = refs_match(status_source.get("unblock_queue", ""), queue_path)
    status_source_matches_platform_audit = refs_match(
        status_source.get("platform_readiness_audit", ""),
        platform_audit_path,
    )
    add_check(checks, "status_source_matches_queue", status_source_matches_queue, str(status_source.get("unblock_queue", "")))
    if not status_source_matches_queue:
        blockers.append("unblock_validation_status_queue_source_mismatch")
    add_check(
        checks,
        "status_source_matches_platform_audit",
        status_source_matches_platform_audit,
        str(status_source.get("platform_readiness_audit", "")),
    )
    if not status_source_matches_platform_audit:
        blockers.append("unblock_validation_status_platform_audit_source_mismatch")

    missing_status_items = sorted(set(queue_by_id).difference(status_by_id))
    stale_status_items = sorted(set(status_by_id).difference(queue_by_id))

    add_check(checks, "all_queue_items_have_status", not missing_status_items, ", ".join(missing_status_items))
    if missing_status_items:
        blockers.append("missing_unblock_validation_status_items")
    add_check(checks, "no_stale_status_items", not stale_status_items, ", ".join(stale_status_items))
    if stale_status_items:
        blockers.append("stale_unblock_validation_status_items")

    active_audit_blockers = {str(blocker) for blocker in platform_audit.get("blockers", [])}
    mismatched_items: list[str] = []
    expected_active_total = 0
    reported_active_total = 0
    readiness_link_total = 0
    for unblock_id, queue_item in queue_by_id.items():
        status_item = status_by_id.get(unblock_id)
        if status_item is None:
            continue
        readiness_blockers = [str(blocker) for blocker in queue_item.get("readiness_blockers", [])]
        expected_active = sorted(blocker for blocker in readiness_blockers if blocker in active_audit_blockers)
        reported_active = sorted(str(blocker) for blocker in status_item.get("readiness_blockers_active", []))
        readiness_link_total += len(readiness_blockers)
        expected_active_total += len(expected_active)
        reported_active_total += len(reported_active)
        if sorted(str(blocker) for blocker in status_item.get("readiness_blockers", [])) != sorted(readiness_blockers):
            mismatched_items.append(f"{unblock_id}:readiness_links")
        elif reported_active != expected_active:
            mismatched_items.append(unblock_id)

    add_check(checks, "readiness_links_match_queue", not any(":readiness_links" in item for item in mismatched_items), ", ".join(mismatched_items))
    if any(":readiness_links" in item for item in mismatched_items):
        blockers.append("unblock_validation_status_readiness_links_mismatch")
    active_mismatches = [item for item in mismatched_items if ":readiness_links" not in item]
    add_check(checks, "active_readiness_blockers_match_audit", not active_mismatches, ", ".join(active_mismatches))
    if active_mismatches:
        blockers.append("active_readiness_blockers_mismatch")

    status_source_summary = (
        status_source.get("source_status_summary", {})
        if isinstance(status_source.get("source_status_summary"), dict)
        else {}
    )
    upstream_fields = ("upstream_ready_validation_only", "upstream_blocked")
    upstream_values = {
        field: [status_summary.get(field), status_source_summary.get(field)]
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
        blockers.append("unblock_validation_status_upstream_summary_mismatch")

    status_missing_handoff_ids = int(status_summary.get("missing_handoff_ids", 0))
    source_all_status_items_have_handoffs = bool(status_source_summary.get("all_status_items_have_handoffs"))
    status_preserves_handoff_coverage = (
        status_missing_handoff_ids == 0
        and source_all_status_items_have_handoffs is True
    )
    add_check(
        checks,
        "status_preserves_handoff_coverage",
        status_preserves_handoff_coverage,
        json.dumps(
            {
                "missing_handoff_ids": status_missing_handoff_ids,
                "source_all_status_items_have_handoffs": source_all_status_items_have_handoffs,
            },
            sort_keys=True,
        ),
    )
    if not status_preserves_handoff_coverage:
        blockers.append("unblock_validation_status_handoff_coverage_mismatch")

    queue_items_count = len(queue_by_id)
    queue_items_from_blocked_claims = int(queue_summary.get("items_from_blocked_claims", 0))
    queue_items_without_command_exposure = int(queue_summary.get("items_without_command_exposure", 0))
    queue_items_with_resolution_command_exposure = int(queue_summary.get("items_with_resolution_command_exposure", 0))
    queue_items_without_resolution_command_exposure = int(queue_summary.get("items_without_resolution_command_exposure", 0))
    status_items_from_blocked_claims = int(status_summary.get("items_from_blocked_claims", 0))
    status_items_without_command_exposure = int(status_summary.get("items_without_command_exposure", 0))
    status_items_with_resolution_command_exposure = int(status_summary.get("items_with_resolution_command_exposure", 0))
    status_items_without_resolution_command_exposure = int(
        status_summary.get("items_without_resolution_command_exposure", 0)
    )
    status_handoff_items_from_blocked_claims = int(status_summary.get("handoff_items_from_blocked_claims", 0))
    status_handoff_items_without_command_exposure = int(status_summary.get("handoff_items_without_command_exposure", 0))
    status_handoff_items_with_resolution_command_exposure = int(
        status_summary.get("handoff_items_with_resolution_command_exposure", 0)
    )
    status_handoff_items_without_resolution_command_exposure = int(
        status_summary.get("handoff_items_without_resolution_command_exposure", 0)
    )
    source_items_from_blocked_claims = int(status_source_summary.get("items_from_blocked_claims", 0))
    source_items_without_command_exposure = int(status_source_summary.get("items_without_command_exposure", 0))
    source_items_with_resolution_command_exposure = int(
        status_source_summary.get("items_with_resolution_command_exposure", 0)
    )
    source_items_without_resolution_command_exposure = int(
        status_source_summary.get("items_without_resolution_command_exposure", 0)
    )
    source_handoff_items_from_blocked_claims = int(status_source_summary.get("handoff_items_from_blocked_claims", 0))
    source_handoff_items_without_command_exposure = int(status_source_summary.get("handoff_items_without_command_exposure", 0))
    source_handoff_items_with_resolution_command_exposure = int(
        status_source_summary.get("handoff_items_with_resolution_command_exposure", 0)
    )
    source_handoff_items_without_resolution_command_exposure = int(
        status_source_summary.get("handoff_items_without_resolution_command_exposure", 0)
    )
    status_preserves_blocked_no_command_counts = all(
        value == queue_items_count
        for value in (
            queue_items_from_blocked_claims,
            queue_items_without_command_exposure,
            status_items_from_blocked_claims,
            status_items_without_command_exposure,
            status_handoff_items_from_blocked_claims,
            status_handoff_items_without_command_exposure,
            source_items_from_blocked_claims,
            source_items_without_command_exposure,
            source_handoff_items_from_blocked_claims,
            source_handoff_items_without_command_exposure,
        )
    )
    add_check(
        checks,
        "status_preserves_blocked_no_command_counts",
        status_preserves_blocked_no_command_counts,
        json.dumps(
            {
                "queue_items": queue_items_count,
                "queue_summary": {
                    "items_from_blocked_claims": queue_items_from_blocked_claims,
                    "items_without_command_exposure": queue_items_without_command_exposure,
                },
                "status_summary": {
                    "items_from_blocked_claims": status_items_from_blocked_claims,
                    "items_without_command_exposure": status_items_without_command_exposure,
                    "handoff_items_from_blocked_claims": status_handoff_items_from_blocked_claims,
                    "handoff_items_without_command_exposure": status_handoff_items_without_command_exposure,
                },
                "status_source": {
                    "items_from_blocked_claims": source_items_from_blocked_claims,
                    "items_without_command_exposure": source_items_without_command_exposure,
                    "handoff_items_from_blocked_claims": source_handoff_items_from_blocked_claims,
                    "handoff_items_without_command_exposure": source_handoff_items_without_command_exposure,
                },
            },
            sort_keys=True,
        ),
    )
    if not status_preserves_blocked_no_command_counts:
        blockers.append("unblock_validation_status_command_exposure_mismatch")
    status_preserves_resolution_command_counts = (
        queue_items_with_resolution_command_exposure
        == status_items_with_resolution_command_exposure
        == status_handoff_items_with_resolution_command_exposure
        == source_items_with_resolution_command_exposure
        == source_handoff_items_with_resolution_command_exposure
        and queue_items_without_resolution_command_exposure
        == status_items_without_resolution_command_exposure
        == status_handoff_items_without_resolution_command_exposure
        == source_items_without_resolution_command_exposure
        == source_handoff_items_without_resolution_command_exposure
        and queue_items_with_resolution_command_exposure + queue_items_without_resolution_command_exposure
        == queue_items_count
    )
    add_check(
        checks,
        "status_preserves_resolution_command_counts",
        status_preserves_resolution_command_counts,
        json.dumps(
            {
                "queue_items": queue_items_count,
                "queue_summary": {
                    "items_with_resolution_command_exposure": queue_items_with_resolution_command_exposure,
                    "items_without_resolution_command_exposure": queue_items_without_resolution_command_exposure,
                },
                "status_summary": {
                    "items_with_resolution_command_exposure": status_items_with_resolution_command_exposure,
                    "items_without_resolution_command_exposure": status_items_without_resolution_command_exposure,
                    "handoff_items_with_resolution_command_exposure": status_handoff_items_with_resolution_command_exposure,
                    "handoff_items_without_resolution_command_exposure": status_handoff_items_without_resolution_command_exposure,
                },
                "status_source": {
                    "items_with_resolution_command_exposure": source_items_with_resolution_command_exposure,
                    "items_without_resolution_command_exposure": source_items_without_resolution_command_exposure,
                    "handoff_items_with_resolution_command_exposure": source_handoff_items_with_resolution_command_exposure,
                    "handoff_items_without_resolution_command_exposure": source_handoff_items_without_resolution_command_exposure,
                },
            },
            sort_keys=True,
        ),
    )
    if not status_preserves_resolution_command_counts:
        blockers.append("unblock_validation_status_resolution_command_exposure_mismatch")

    queue_source = queue.get("source", {}) if isinstance(queue.get("source"), dict) else {}
    queue_source_summary = (
        queue_source.get("source_status_summary", {})
        if isinstance(queue_source.get("source_status_summary"), dict)
        else {}
    )
    queue_goal_snapshot = read_goal_snapshot(queue_source_summary)
    status_goal_snapshot = read_goal_snapshot(status_source_summary)
    goal_snapshot_matches_sources = queue_goal_snapshot is not None and queue_goal_snapshot == status_goal_snapshot
    add_check(
        checks,
        "goal_snapshot_matches_sources",
        goal_snapshot_matches_sources,
        json.dumps({"queue": queue_goal_snapshot, "status": status_goal_snapshot}, sort_keys=True),
    )
    if not goal_snapshot_matches_sources:
        blockers.append("unblock_validation_status_goal_snapshot_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): check for check in checks}
    upstream_ready_validation_only = int(status_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(status_summary.get("upstream_blocked", 0))
    source_status_summary = {
        "unblock_queue_validation": check_by_name["unblock_queue_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["unblock_queue_valid"]["passed"]
        else "invalid",
        "unblock_validation_status_validation": check_by_name["unblock_validation_status_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["unblock_validation_status_valid"]["passed"]
        else "invalid",
        "platform_readiness_audit_validation": check_by_name["platform_readiness_audit_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["platform_readiness_audit_valid"]["passed"]
        else "invalid",
        "unblock_queue_valid": check_by_name["unblock_queue_valid"]["passed"] is True,
        "unblock_validation_status_valid": check_by_name["unblock_validation_status_valid"]["passed"] is True,
        "platform_readiness_audit_valid": check_by_name["platform_readiness_audit_valid"]["passed"] is True,
        "status_source_matches_queue": status_source_matches_queue,
        "status_source_matches_platform_audit": status_source_matches_platform_audit,
        "all_queue_items_have_status": not missing_status_items,
        "no_stale_status_items": not stale_status_items,
        "readiness_links_match_queue": not any(":readiness_links" in item for item in mismatched_items),
        "active_readiness_blockers_match_audit": not active_mismatches,
        "upstream_summary_matches": check_by_name.get("upstream_summary_matches", {}).get("passed") is True,
        "status_preserves_handoff_coverage": status_preserves_handoff_coverage,
        "status_preserves_blocked_no_command_counts": status_preserves_blocked_no_command_counts,
        "status_preserves_resolution_command_counts": status_preserves_resolution_command_counts,
        "goal_snapshot_matches_sources": goal_snapshot_matches_sources,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "blocker_count": len(blockers),
        "queue_items": len(queue_by_id),
        "status_items": len(status_by_id),
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "source_mismatches": sum(
            1 for matched in [status_source_matches_queue, status_source_matches_platform_audit] if not matched
        ),
        "missing_status_items": len(missing_status_items),
        "stale_status_items": len(stale_status_items),
        "readiness_blocker_links": readiness_link_total,
        "active_readiness_blockers_expected": expected_active_total,
        "active_readiness_blockers_reported": reported_active_total,
        "mismatched_active_readiness_items": len(active_mismatches),
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "missing_handoff_ids": status_missing_handoff_ids,
        "items_from_blocked_claims": status_items_from_blocked_claims,
        "items_without_command_exposure": status_items_without_command_exposure,
        "items_with_resolution_command_exposure": status_items_with_resolution_command_exposure,
        "items_without_resolution_command_exposure": status_items_without_resolution_command_exposure,
        "handoff_items_from_blocked_claims": status_handoff_items_from_blocked_claims,
        "handoff_items_without_command_exposure": status_handoff_items_without_command_exposure,
        "handoff_items_with_resolution_command_exposure": status_handoff_items_with_resolution_command_exposure,
        "handoff_items_without_resolution_command_exposure": status_handoff_items_without_resolution_command_exposure,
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
        "api_version": "tamandua.io/ml-unblock-validation-status-consistency/v1",
        "kind": "MLUnblockValidationStatusConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-unblock-validation-status-consistency",
            "claim_boundary": (
                "No-execution ML unblock validation status consistency probe only. Does not run launchers, "
                "commands, acquisition, training, inference, publication, benchmarks, or live services."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "unblock_queue": str(queue_path),
            "unblock_validation_status": str(status_path),
            "platform_readiness_audit": str(platform_audit_path),
        },
        "summary": {
            "queue_items": len(queue_by_id),
            "status_items": len(status_by_id),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "source_mismatches": sum(
                1 for matched in [status_source_matches_queue, status_source_matches_platform_audit] if not matched
            ),
            "missing_status_items": len(missing_status_items),
            "stale_status_items": len(stale_status_items),
            "readiness_blocker_links": readiness_link_total,
            "active_readiness_blockers_expected": expected_active_total,
            "active_readiness_blockers_reported": reported_active_total,
            "mismatched_active_readiness_items": len(active_mismatches),
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "missing_handoff_ids": status_missing_handoff_ids,
            "items_from_blocked_claims": status_items_from_blocked_claims,
            "items_without_command_exposure": status_items_without_command_exposure,
            "items_with_resolution_command_exposure": status_items_with_resolution_command_exposure,
            "items_without_resolution_command_exposure": status_items_without_resolution_command_exposure,
            "handoff_items_from_blocked_claims": status_handoff_items_from_blocked_claims,
            "handoff_items_without_command_exposure": status_handoff_items_without_command_exposure,
            "handoff_items_with_resolution_command_exposure": status_handoff_items_with_resolution_command_exposure,
            "handoff_items_without_resolution_command_exposure": status_handoff_items_without_resolution_command_exposure,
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
        "# ML Unblock Validation Status Consistency",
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
    parser.add_argument("--unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--unblock-validation-status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_PLATFORM_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-validation-status-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-validation-status-consistency.md")
    parser.add_argument("--report-id", default="20260604T_ml_unblock_validation_status_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        queue_path=args.unblock_queue,
        status_path=args.unblock_validation_status,
        platform_audit_path=args.platform_readiness_audit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_unblock_validation_status_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
