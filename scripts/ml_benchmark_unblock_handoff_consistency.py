#!/usr/bin/env python3
"""
Check consistency between benchmark unblock queue and per-item handoff bundle.

This is a no-execution consistency probe. It validates existing artifacts and
reads Markdown handoff files, but does not run launchers, acquisition,
publication, training, inference, benchmarks, or live services.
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
    ML_BENCHMARK_UNBLOCK_HANDOFF_BUNDLE_SCHEMA,
    ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA,
    ContractError,
    resolve_report_path,
    validate_contract,
    validate_ml_benchmark_unblock_handoff_bundle,
    validate_ml_benchmark_unblock_queue,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-queue.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-bundle.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")
GOAL_STATUS_FIELDS = [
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
    "missing_requirement_ids",
    "evidence_status_summary",
    "next_unproven_requirement",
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


def command_sha256(command: str) -> str:
    return hashlib.sha256(command.encode("utf-8")).hexdigest()


def empty_category_counts() -> dict[str, int]:
    return {category: 0 for category in CATEGORY_NAMES}


def count_categories(items: list[dict[str, Any]]) -> dict[str, int]:
    counts = empty_category_counts()
    for item in items:
        category = str(item.get("category", "other"))
        counts[category if category in counts else "other"] += 1
    return counts


def count_categories_by_resolution(items: list[dict[str, Any]], resolution_state: str) -> dict[str, int]:
    counts = empty_category_counts()
    for item in items:
        if str(item.get("resolution_state", "pending")) != resolution_state:
            continue
        category = str(item.get("category", "other"))
        counts[category if category in counts else "other"] += 1
    return counts


def flat_category_counts(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    counts = empty_category_counts()
    for category in CATEGORY_NAMES:
        if category not in value:
            return None
        counts[category] = int(value[category])
    return counts


def item_category_counts(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    key_map = {
        "dependency": "dependency_items",
        "artifact": "artifact_items",
        "env": "env_items",
        "other": "other_items",
    }
    counts = empty_category_counts()
    for category, key in key_map.items():
        if key not in value:
            return None
        counts[category] = int(value[key])
    return counts


def upstream_summary(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    required = ("upstream_ready_validation_only", "upstream_blocked")
    if any(key not in value for key in required):
        return None
    return {key: int(value[key]) for key in required}


def read_goal_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not set(GOAL_STATUS_FIELDS).issubset(value):
        return None
    return {field: value[field] for field in GOAL_STATUS_FIELDS}


def build_report(*, report_id: str, queue_path: Path, bundle_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        queue_mode = validate_contract(queue_path, ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA, validate_ml_benchmark_unblock_queue)
        queue = load_json(queue_path)
        add_check(checks, "benchmark_unblock_queue_valid", True, f"{queue_path} ({queue_mode})")
    except (ContractError, OSError, ValueError) as exc:
        queue_mode = "failed"
        queue = {"items": []}
        blockers.append("benchmark_unblock_queue_invalid")
        add_check(checks, "benchmark_unblock_queue_valid", False, str(exc))

    try:
        bundle_mode = validate_contract(
            bundle_path,
            ML_BENCHMARK_UNBLOCK_HANDOFF_BUNDLE_SCHEMA,
            validate_ml_benchmark_unblock_handoff_bundle,
        )
        bundle = load_json(bundle_path)
        add_check(checks, "benchmark_unblock_handoff_bundle_valid", True, f"{bundle_path} ({bundle_mode})")
    except (ContractError, OSError, ValueError) as exc:
        bundle_mode = "failed"
        bundle = {"handoff_files": []}
        blockers.append("benchmark_unblock_handoff_bundle_invalid")
        add_check(checks, "benchmark_unblock_handoff_bundle_valid", False, str(exc))

    queue_by_id = {item["unblock_id"]: item for item in queue.get("items", [])}
    bundle_by_id = {item["unblock_id"]: item for item in bundle.get("handoff_files", [])}
    bundle_source = bundle.get("source", {}) if isinstance(bundle.get("source"), dict) else {}
    bundle_source_matches_queue = refs_match(
        bundle_source.get("benchmark_unblock_queue", ""),
        queue_path,
    )
    add_check(
        checks,
        "bundle_source_matches_queue",
        bundle_source_matches_queue,
        str(bundle_source.get("benchmark_unblock_queue", "")),
    )
    if not bundle_source_matches_queue:
        blockers.append("benchmark_unblock_handoff_bundle_queue_source_mismatch")

    queue_ids = set(queue_by_id)
    bundle_ids = set(bundle_by_id)

    missing_handoffs = sorted(queue_ids.difference(bundle_ids))
    stale_handoffs = sorted(bundle_ids.difference(queue_ids))
    add_check(checks, "all_queue_items_have_handoffs", not missing_handoffs, ", ".join(missing_handoffs))
    add_check(checks, "no_stale_handoffs", not stale_handoffs, ", ".join(stale_handoffs))
    if missing_handoffs:
        blockers.append("missing_benchmark_unblock_handoff_files")
    if stale_handoffs:
        blockers.append("stale_benchmark_unblock_handoff_files")

    field_mismatches: list[str] = []
    command_hash_mismatches: list[str] = []
    content_mismatches: list[str] = []
    manifest_parent = bundle_path.parent
    for unblock_id in sorted(queue_ids.intersection(bundle_ids)):
        queue_item = queue_by_id[unblock_id]
        bundle_item = bundle_by_id[unblock_id]
        for field in ["lane_id", "scope", "parallel_group", "category", "target", "priority"]:
            if queue_item[field] != bundle_item[field]:
                field_mismatches.append(f"{unblock_id}:{field}")
        expected_command_sha = command_sha256(str(bundle_item["validation_command"]))
        if str(bundle_item.get("validation_command_sha256", "")) != expected_command_sha:
            command_hash_mismatches.append(f"{unblock_id}:validation_command_sha256")

        handoff_path = resolve_report_path(str(bundle_item["path"]), manifest_parent)
        if not handoff_path.exists():
            content_mismatches.append(f"{unblock_id}:missing_file")
            continue
        content = handoff_path.read_text(encoding="utf-8")
        required_fragments = [
            str(queue_item["unblock_id"]),
            str(queue_item["lane_id"]),
            str(queue_item["scope"]),
            str(queue_item["parallel_group"]),
            str(queue_item["category"]),
            str(queue_item["target"]),
            str(queue_item["blocker"]),
            str(bundle_item["expected_evidence"]),
            str(bundle_item["validation_command"]),
            expected_command_sha,
        ]
        required_fragments.extend(str(path) for path in bundle_item.get("readiness_evidence_paths", []))
        missing_fragments = [fragment for fragment in required_fragments if fragment not in content]
        if missing_fragments:
            content_mismatches.append(f"{unblock_id}:{','.join(missing_fragments)}")

    add_check(checks, "handoff_fields_match_queue", not field_mismatches, ", ".join(field_mismatches))
    add_check(checks, "handoff_markdown_matches_manifest", not content_mismatches, ", ".join(content_mismatches))
    if field_mismatches:
        blockers.append("benchmark_unblock_handoff_field_mismatch")
    add_check(
        checks,
        "validation_command_hashes_match",
        not command_hash_mismatches,
        ", ".join(command_hash_mismatches),
    )
    if command_hash_mismatches:
        blockers.append("benchmark_unblock_validation_command_hash_mismatch")
    if content_mismatches:
        blockers.append("benchmark_unblock_handoff_content_mismatch")

    queue_category_counts = count_categories(list(queue_by_id.values()))
    handoff_category_counts = count_categories(list(bundle_by_id.values()))
    pending_by_category = count_categories_by_resolution(list(queue_by_id.values()), "pending")
    resolved_by_category = count_categories_by_resolution(list(queue_by_id.values()), "resolved")
    queue_summary_categories = flat_category_counts(queue.get("summary") if isinstance(queue.get("summary"), dict) else None)
    queue_source = queue.get("source", {}) if isinstance(queue.get("source"), dict) else {}
    queue_source_summary = (
        queue_source.get("source_status_summary", {})
        if isinstance(queue_source.get("source_status_summary"), dict)
        else {}
    )
    queue_source_categories = item_category_counts(queue_source_summary)
    bundle_summary_categories = flat_category_counts(bundle.get("summary") if isinstance(bundle.get("summary"), dict) else None)
    bundle_source_summary = (
        bundle_source.get("source_status_summary", {})
        if isinstance(bundle_source.get("source_status_summary"), dict)
        else {}
    )
    bundle_source_categories = flat_category_counts(bundle_source_summary)
    category_rollups = [
        queue_category_counts,
        handoff_category_counts,
        queue_summary_categories,
        queue_source_categories,
        bundle_summary_categories,
        bundle_source_categories,
    ]
    category_rollups_match = all(rollup == queue_category_counts for rollup in category_rollups)
    category_detail = json.dumps(
        {
            "queue_items": queue_category_counts,
            "handoff_files": handoff_category_counts,
            "queue_summary": queue_summary_categories,
            "queue_source": queue_source_categories,
            "bundle_summary": bundle_summary_categories,
            "bundle_source": bundle_source_categories,
        },
        sort_keys=True,
    )
    add_check(checks, "category_rollups_match", category_rollups_match, category_detail)
    if not category_rollups_match:
        blockers.append("benchmark_unblock_category_rollup_mismatch")

    queue_upstream = upstream_summary(queue.get("summary") if isinstance(queue.get("summary"), dict) else None)
    bundle_upstream = upstream_summary(bundle.get("summary") if isinstance(bundle.get("summary"), dict) else None)
    upstream_summary_matches = queue_upstream is not None and queue_upstream == bundle_upstream
    add_check(
        checks,
        "upstream_summary_matches",
        upstream_summary_matches,
        json.dumps({"queue": queue_upstream, "bundle": bundle_upstream}, sort_keys=True),
    )
    if not upstream_summary_matches:
        blockers.append("benchmark_unblock_upstream_summary_mismatch")

    queue_goal_snapshot = read_goal_snapshot(queue_source_summary)
    bundle_goal_snapshot = read_goal_snapshot(bundle_source_summary)
    goal_snapshot_matches_queue = queue_goal_snapshot is not None and queue_goal_snapshot == bundle_goal_snapshot
    add_check(
        checks,
        "goal_snapshot_matches_queue",
        goal_snapshot_matches_queue,
        json.dumps({"queue": queue_goal_snapshot, "bundle": bundle_goal_snapshot}, sort_keys=True),
    )
    if not goal_snapshot_matches_queue:
        blockers.append("benchmark_unblock_goal_snapshot_mismatch")

    bundle_summary = bundle.get("summary", {}) if isinstance(bundle.get("summary"), dict) else {}
    bundle_validation_command_count = int(bundle_summary.get("validation_command_count", 0))
    bundle_validation_only_commands = int(bundle_summary.get("validation_only_commands", 0))
    source_validation_command_count = int(bundle_source_summary.get("validation_command_count", 0))
    source_validation_only_commands = int(bundle_source_summary.get("validation_only_commands", 0))
    manifest_validation_command_count = sum(
        1 for item in bundle_by_id.values() if str(item.get("validation_command", "")).strip()
    )
    manifest_validation_only_commands = sum(
        1
        for item in bundle_by_id.values()
        if str(item.get("validation_command", "")).strip() and "-Execute" not in str(item.get("validation_command", ""))
    )
    validation_commands_preserved = (
        len(bundle_by_id)
        == bundle_validation_command_count
        == bundle_validation_only_commands
        == source_validation_command_count
        == source_validation_only_commands
        == manifest_validation_command_count
        == manifest_validation_only_commands
    )
    add_check(
        checks,
        "validation_commands_preserved",
        validation_commands_preserved,
        json.dumps(
            {
                "handoff_files": len(bundle_by_id),
                "bundle_summary": {
                    "validation_command_count": bundle_validation_command_count,
                    "validation_only_commands": bundle_validation_only_commands,
                },
                "bundle_source": {
                    "validation_command_count": source_validation_command_count,
                    "validation_only_commands": source_validation_only_commands,
                },
                "manifest": {
                    "validation_command_count": manifest_validation_command_count,
                    "validation_only_commands": manifest_validation_only_commands,
                },
            },
            sort_keys=True,
        ),
    )
    if not validation_commands_preserved:
        blockers.append("benchmark_unblock_validation_command_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): bool(check["passed"]) for check in checks}
    source_status_summary = {
        "benchmark_unblock_queue_validation": queue_mode,
        "benchmark_unblock_handoff_bundle_validation": bundle_mode,
        "queue_validated": queue_mode in {"jsonschema+built-in", "built-in"},
        "bundle_validated": bundle_mode in {"jsonschema+built-in", "built-in"},
        "bundle_source_matches_queue": check_by_name.get("bundle_source_matches_queue", False),
        "all_queue_items_have_handoffs": check_by_name.get("all_queue_items_have_handoffs", False),
        "no_stale_handoffs": check_by_name.get("no_stale_handoffs", False),
        "handoff_fields_match_queue": check_by_name.get("handoff_fields_match_queue", False),
        "validation_command_hashes_match": check_by_name.get("validation_command_hashes_match", False),
        "handoff_markdown_matches_manifest": check_by_name.get("handoff_markdown_matches_manifest", False),
        "category_rollups_match": check_by_name.get("category_rollups_match", False),
        "upstream_summary_matches": check_by_name.get("upstream_summary_matches", False),
        "goal_snapshot_matches_queue": check_by_name.get("goal_snapshot_matches_queue", False),
        "validation_commands_preserved": check_by_name.get("validation_commands_preserved", False),
        "passed_checks": sum(1 for check in checks if check["passed"]),
        "failed_checks": sum(1 for check in checks if not check["passed"]),
        "check_count": len(checks),
        "blocker_count": len(blockers),
        "queue_items": len(queue_ids),
        "handoff_files": len(bundle_ids),
        "source_mismatches": 0 if bundle_source_matches_queue else 1,
        "missing_handoffs": len(missing_handoffs),
        "stale_handoffs": len(stale_handoffs),
        "command_hash_mismatches": len(command_hash_mismatches),
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "upstream_ready_validation_only": int((queue_upstream or {}).get("upstream_ready_validation_only", 0)),
        "upstream_blocked": int((queue_upstream or {}).get("upstream_blocked", 0)),
        "validation_command_count": manifest_validation_command_count,
        "validation_only_commands": manifest_validation_only_commands,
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
        "api_version": "tamandua.io/ml-benchmark-unblock-handoff-consistency/v1",
        "kind": "MLBenchmarkUnblockHandoffConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-unblock-handoff-consistency",
            "claim_boundary": (
                "No-execution ML benchmark unblock handoff consistency probe only. Does not run launchers, "
                "execute commands, acquire samples, publish manifests, train models, run inference, or benchmarks."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "benchmark_unblock_queue": str(queue_path),
            "benchmark_unblock_handoff_bundle": str(bundle_path),
        },
        "summary": {
            "queue_items": len(queue_ids),
            "handoff_files": len(bundle_ids),
            "source_mismatches": 0 if bundle_source_matches_queue else 1,
            "missing_handoffs": len(missing_handoffs),
            "stale_handoffs": len(stale_handoffs),
            "command_hash_mismatches": len(command_hash_mismatches),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "upstream_ready_validation_only": int((queue_upstream or {}).get("upstream_ready_validation_only", 0)),
            "upstream_blocked": int((queue_upstream or {}).get("upstream_blocked", 0)),
            "validation_command_count": manifest_validation_command_count,
            "validation_only_commands": manifest_validation_only_commands,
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
        "# ML Benchmark Unblock Handoff Consistency",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Consistent: `{report['consistent']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Blockers",
        "",
    ]
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-consistency.md")
    parser.add_argument("--report-id", default="20260604T_ml_benchmark_unblock_handoff_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, queue_path=args.benchmark_unblock_queue, bundle_path=args.bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_unblock_handoff_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
