#!/usr/bin/env python3
"""
Check consistency between ML parallel dispatch blockers and unblock queue.

This no-execution probe validates the existing dispatch and unblock queue, then
checks that every dispatch blocker has exactly one queue item and every queue
item maps back to a dispatch blocker.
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
    ML_PARALLEL_WORK_PACKAGES_SCHEMA,
    ML_UNBLOCK_QUEUE_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_platform_readiness_audit,
    validate_ml_parallel_work_packages,
    validate_ml_unblock_queue,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_DISPATCH = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260604T-ml-unblock-queue.json"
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


def blocker_key(claim_id: str, blocker: str) -> str:
    return f"{claim_id}|{blocker}"


def normalize_ref(path: Path | str) -> Path:
    value = Path(str(path))
    if not value.is_absolute():
        value = ROOT / value
    return value.expanduser().resolve()


def refs_match(left: Path | str, right: Path | str) -> bool:
    return normalize_ref(left) == normalize_ref(right)


def read_goal_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not set(GOAL_STATUS_FIELDS).issubset(value):
        return None
    return {field: value[field] for field in GOAL_STATUS_FIELDS}


def build_report(
    *,
    report_id: str,
    dispatch_path: Path,
    queue_path: Path,
    platform_audit_path: Path = DEFAULT_PLATFORM_AUDIT,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        dispatch = load_json(dispatch_path)
        if dispatch.get("api_version") != "tamandua.io/ml-parallel-work-packages/v1" or dispatch.get("kind") != "MLParallelWorkPackages":
            raise ValueError(f"{dispatch_path}: expected ML parallel work packages artifact")
        dispatch_mode = "built-in"
        add_check(checks, "dispatch_valid", True, f"{dispatch_path} ({dispatch_mode})")
    except (ContractError, OSError, ValueError) as exc:
        dispatch = {"claims": []}
        blockers.append("dispatch_invalid")
        add_check(checks, "dispatch_valid", False, str(exc))

    try:
        queue_mode = validate_contract(queue_path, ML_UNBLOCK_QUEUE_SCHEMA, validate_ml_unblock_queue)
        queue = load_json(queue_path)
        add_check(checks, "unblock_queue_valid", True, f"{queue_path} ({queue_mode})")
    except (ContractError, OSError, ValueError) as exc:
        queue = {"items": []}
        blockers.append("unblock_queue_invalid")
        add_check(checks, "unblock_queue_valid", False, str(exc))

    try:
        audit_mode = validate_contract(
            platform_audit_path,
            ML_PLATFORM_READINESS_AUDIT_SCHEMA,
            validate_ml_platform_readiness_audit,
        )
        add_check(checks, "platform_readiness_audit_valid", True, f"{platform_audit_path} ({audit_mode})")
    except (ContractError, OSError, ValueError) as exc:
        blockers.append("platform_readiness_audit_invalid")
        add_check(checks, "platform_readiness_audit_valid", False, str(exc))

    queue_source = queue.get("source", {}) if isinstance(queue.get("source"), dict) else {}
    dispatch_summary = dispatch.get("summary", {}) if isinstance(dispatch.get("summary"), dict) else {}
    queue_summary = queue.get("summary", {}) if isinstance(queue.get("summary"), dict) else {}
    queue_source_summary = (
        queue_source.get("source_status_summary", {})
        if isinstance(queue_source.get("source_status_summary"), dict)
        else {}
    )
    upstream_ready_validation_only = int(dispatch_summary.get("ready_validation_only", 0))
    upstream_blocked = int(dispatch_summary.get("blocked", 0))
    queue_upstream_ready_validation_only = int(queue_summary.get("upstream_ready_validation_only", 0))
    queue_upstream_blocked = int(queue_summary.get("upstream_blocked", 0))
    queue_items_count = len(queue.get("items", []))
    queue_items_from_blocked_claims = int(queue_summary.get("items_from_blocked_claims", 0))
    queue_items_without_command_exposure = int(queue_summary.get("items_without_command_exposure", 0))
    queue_source_items_from_blocked_claims = int(queue_source_summary.get("items_from_blocked_claims", 0))
    queue_source_items_without_command_exposure = int(queue_source_summary.get("items_without_command_exposure", 0))
    queue_source_upstream_ready_validation_only = int(queue_source_summary.get("upstream_ready_validation_only", 0))
    queue_source_upstream_blocked = int(queue_source_summary.get("upstream_blocked", 0))
    queue_source_matches_dispatch = refs_match(queue_source.get("parallel_work_packages", ""), dispatch_path)
    queue_source_matches_platform_audit = refs_match(
        queue_source.get("platform_readiness_audit", ""),
        platform_audit_path,
    )
    add_check(
        checks,
        "queue_source_matches_dispatch",
        queue_source_matches_dispatch,
        str(queue_source.get("parallel_work_packages", "")),
    )
    if not queue_source_matches_dispatch:
        blockers.append("unblock_queue_dispatch_source_mismatch")
    add_check(
        checks,
        "queue_source_matches_platform_audit",
        queue_source_matches_platform_audit,
        str(queue_source.get("platform_readiness_audit", "")),
    )
    if not queue_source_matches_platform_audit:
        blockers.append("unblock_queue_platform_audit_source_mismatch")

    dispatch_blockers = {
        blocker_key(claim["claim_id"], blocker)
        for claim in dispatch.get("claims", [])
        for blocker in claim.get("blockers", [])
    }
    queue_blockers = {
        blocker_key(item["claim_id"], item["blocker"])
        for item in queue.get("items", [])
    }
    missing_queue_items = sorted(dispatch_blockers.difference(queue_blockers))
    stale_queue_items = sorted(queue_blockers.difference(dispatch_blockers))

    add_check(checks, "all_dispatch_blockers_queued", not missing_queue_items, ", ".join(missing_queue_items))
    if missing_queue_items:
        blockers.append("missing_unblock_queue_items")
    add_check(checks, "no_stale_queue_items", not stale_queue_items, ", ".join(stale_queue_items))
    if stale_queue_items:
        blockers.append("stale_unblock_queue_items")
    upstream_summary_matches = (
        upstream_ready_validation_only == queue_upstream_ready_validation_only == queue_source_upstream_ready_validation_only
        and upstream_blocked == queue_upstream_blocked == queue_source_upstream_blocked
    )
    add_check(
        checks,
        "upstream_summary_matches",
        upstream_summary_matches,
        json.dumps(
            {
                "dispatch": {
                    "ready_validation_only": upstream_ready_validation_only,
                    "blocked": upstream_blocked,
                },
                "queue_summary": {
                    "upstream_ready_validation_only": queue_upstream_ready_validation_only,
                    "upstream_blocked": queue_upstream_blocked,
                },
                "queue_source": {
                    "upstream_ready_validation_only": queue_source_upstream_ready_validation_only,
                    "upstream_blocked": queue_source_upstream_blocked,
                },
            },
            sort_keys=True,
        ),
    )
    if not upstream_summary_matches:
        blockers.append("unblock_queue_upstream_summary_mismatch")

    queue_items_blocked_without_command_exposure = (
        queue_items_from_blocked_claims == queue_items_count
        and queue_items_without_command_exposure == queue_items_count
        and queue_source_items_from_blocked_claims == queue_items_count
        and queue_source_items_without_command_exposure == queue_items_count
    )
    add_check(
        checks,
        "queue_items_blocked_without_command_exposure",
        queue_items_blocked_without_command_exposure,
        json.dumps(
            {
                "queue_items": queue_items_count,
                "summary_items_from_blocked_claims": queue_items_from_blocked_claims,
                "summary_items_without_command_exposure": queue_items_without_command_exposure,
                "source_items_from_blocked_claims": queue_source_items_from_blocked_claims,
                "source_items_without_command_exposure": queue_source_items_without_command_exposure,
            },
            sort_keys=True,
        ),
    )
    if not queue_items_blocked_without_command_exposure:
        blockers.append("unblock_queue_command_exposure_mismatch")

    queue_goal_snapshot = read_goal_snapshot(queue_source_summary)
    queue_summary_goal_snapshot = read_goal_snapshot(queue_summary)
    goal_snapshot_matches_queue_summary = (
        queue_goal_snapshot is not None and queue_goal_snapshot == queue_summary_goal_snapshot
    )
    add_check(
        checks,
        "goal_snapshot_matches_queue_summary",
        goal_snapshot_matches_queue_summary,
        json.dumps({"queue_source": queue_goal_snapshot, "queue_summary": queue_summary_goal_snapshot}, sort_keys=True),
    )
    if not goal_snapshot_matches_queue_summary:
        blockers.append("unblock_queue_goal_snapshot_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "parallel_work_packages_validation": check_by_name["dispatch_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["dispatch_valid"]["passed"]
        else "invalid",
        "unblock_queue_validation": check_by_name["unblock_queue_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["unblock_queue_valid"]["passed"]
        else "invalid",
        "platform_readiness_audit_validation": check_by_name["platform_readiness_audit_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["platform_readiness_audit_valid"]["passed"]
        else "invalid",
        "dispatch_valid": check_by_name["dispatch_valid"]["passed"] is True,
        "unblock_queue_valid": check_by_name["unblock_queue_valid"]["passed"] is True,
        "platform_readiness_audit_valid": check_by_name["platform_readiness_audit_valid"]["passed"] is True,
        "queue_source_matches_dispatch": queue_source_matches_dispatch,
        "queue_source_matches_platform_audit": queue_source_matches_platform_audit,
        "all_dispatch_blockers_queued": not missing_queue_items,
        "no_stale_queue_items": not stale_queue_items,
        "upstream_summary_matches": upstream_summary_matches,
        "queue_items_blocked_without_command_exposure": queue_items_blocked_without_command_exposure,
        "goal_snapshot_matches_queue_summary": goal_snapshot_matches_queue_summary,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "blocker_count": len(blockers),
        "dispatch_blockers": len(dispatch_blockers),
        "queue_items": len(queue_blockers),
        "items_from_blocked_claims": queue_items_from_blocked_claims,
        "items_without_command_exposure": queue_items_without_command_exposure,
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "source_mismatches": sum(
            1 for passed in (queue_source_matches_dispatch, queue_source_matches_platform_audit) if not passed
        ),
        "missing_queue_items": len(missing_queue_items),
        "stale_queue_items": len(stale_queue_items),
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
        "api_version": "tamandua.io/ml-unblock-queue-consistency/v1",
        "kind": "MLUnblockQueueConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-unblock-queue-consistency",
            "claim_boundary": (
                "No-execution ML unblock queue consistency probe only. Does not run launchers, commands, "
                "acquisition, training, inference, or benchmarks."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "parallel_work_packages": str(dispatch_path),
            "unblock_queue": str(queue_path),
            "platform_readiness_audit": str(platform_audit_path),
        },
        "summary": {
            "dispatch_blockers": len(dispatch_blockers),
            "queue_items": len(queue_blockers),
            "items_from_blocked_claims": queue_items_from_blocked_claims,
            "items_without_command_exposure": queue_items_without_command_exposure,
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "source_mismatches": sum(
                1 for passed in (queue_source_matches_dispatch, queue_source_matches_platform_audit) if not passed
            ),
            "missing_queue_items": len(missing_queue_items),
            "stale_queue_items": len(stale_queue_items),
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
        "# ML Unblock Queue Consistency",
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
    parser.add_argument("--dispatch", type=Path, default=DEFAULT_DISPATCH)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_PLATFORM_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-queue-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-queue-consistency.md")
    parser.add_argument("--report-id", default="20260604T_ml_unblock_queue_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        dispatch_path=args.dispatch,
        queue_path=args.queue,
        platform_audit_path=args.platform_readiness_audit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_unblock_queue_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
