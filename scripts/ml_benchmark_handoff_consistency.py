#!/usr/bin/env python3
"""
Check consistency between ML benchmark matrix and per-lane handoff bundle.

This is a no-execution consistency probe. It validates existing artifacts and
reads Markdown handoff files, but does not run launchers, commands, training,
inference, benchmarks, acquisition, or live services.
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
    ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA,
    ML_BENCHMARK_HANDOFF_BUNDLE_SCHEMA,
    ContractError,
    resolve_report_path,
    validate_contract,
    validate_ml_benchmark_execution_matrix,
    validate_ml_benchmark_handoff_bundle,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MATRIX = DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260604T-ml-benchmark-handoff-bundle.json"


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


def guarded_command_fingerprints(commands: dict[str, Any]) -> list[dict[str, str]]:
    fingerprints: list[dict[str, str]] = []
    for name in ("validation_command", "execute_command"):
        command = commands.get(name)
        if command:
            fingerprints.append(
                {
                    "name": name,
                    "command_sha256": hashlib.sha256(str(command).encode("utf-8")).hexdigest(),
                }
            )
    return fingerprints


def empty_status_counts() -> dict[str, int]:
    return {"evidence_exists": 0, "ready_validation_only": 0, "blocked": 0}


def count_statuses(items: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts = empty_status_counts()
    for item in items:
        status = str(item.get(field, ""))
        if status == "evidence_exists":
            counts["evidence_exists"] += 1
        elif status == "ready_validation_only":
            counts["ready_validation_only"] += 1
        elif status.startswith("blocked_"):
            counts["blocked"] += 1
    return counts


def read_status_counts(value: Any, *, source_suffix: bool = False) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    if source_suffix:
        keys = {
            "evidence_exists": "evidence_exists_lanes",
            "ready_validation_only": "ready_validation_only_lanes",
            "blocked": "blocked_lanes",
        }
    else:
        keys = {
            "evidence_exists": "evidence_exists",
            "ready_validation_only": "ready_validation_only",
            "blocked": "blocked",
        }
    counts = empty_status_counts()
    for name, key in keys.items():
        if key not in value:
            return None
        counts[name] = int(value[key])
    return counts


def read_parallel_summary(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    required = {
        "parallel_claims",
        "ready_validation_only_claims",
        "blocked_claims",
        "evidence_exists_claims",
        "ready_validation_only_claim_ids",
        "blocked_claim_ids",
        "evidence_exists_claim_ids",
    }
    if not required.issubset(value):
        return None
    return {
        "parallel_claims": int(value["parallel_claims"]),
        "ready_validation_only_claims": int(value["ready_validation_only_claims"]),
        "blocked_claims": int(value["blocked_claims"]),
        "evidence_exists_claims": int(value["evidence_exists_claims"]),
        "ready_validation_only_claim_ids": [str(item) for item in value["ready_validation_only_claim_ids"]],
        "blocked_claim_ids": [str(item) for item in value["blocked_claim_ids"]],
        "evidence_exists_claim_ids": [str(item) for item in value["evidence_exists_claim_ids"]],
    }


def read_goal_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not set(GOAL_STATUS_FIELDS).issubset(value):
        return None
    return {field: value[field] for field in GOAL_STATUS_FIELDS}


def actual_handoff_files(bundle: dict[str, Any], manifest_parent: Path) -> set[Path]:
    lane_files = bundle.get("lane_files", []) if isinstance(bundle.get("lane_files"), list) else []
    expected_paths = [
        resolve_report_path(str(item["path"]), manifest_parent)
        for item in lane_files
        if isinstance(item, dict) and item.get("path")
    ]
    output_dir_ref = bundle.get("output_dir")
    if output_dir_ref:
        output_dir = resolve_report_path(str(output_dir_ref), manifest_parent)
    elif expected_paths:
        output_dir = expected_paths[0].parent
    else:
        output_dir = manifest_parent
    return {path.resolve() for path in output_dir.glob("ml-*.md") if path.is_file()}


def build_report(*, report_id: str, matrix_path: Path, bundle_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        matrix_mode = validate_contract(matrix_path, ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA, validate_ml_benchmark_execution_matrix)
        matrix = load_json(matrix_path)
        add_check(checks, "benchmark_matrix_valid", True, f"{matrix_path} ({matrix_mode})")
    except (ContractError, OSError, ValueError) as exc:
        matrix_mode = "failed"
        matrix = {"lanes": []}
        blockers.append("benchmark_matrix_invalid")
        add_check(checks, "benchmark_matrix_valid", False, str(exc))

    try:
        bundle_mode = validate_contract(bundle_path, ML_BENCHMARK_HANDOFF_BUNDLE_SCHEMA, validate_ml_benchmark_handoff_bundle)
        bundle = load_json(bundle_path)
        add_check(checks, "benchmark_handoff_bundle_valid", True, f"{bundle_path} ({bundle_mode})")
    except (ContractError, OSError, ValueError) as exc:
        bundle_mode = "failed"
        bundle = {"lane_files": []}
        blockers.append("benchmark_handoff_bundle_invalid")
        add_check(checks, "benchmark_handoff_bundle_valid", False, str(exc))

    matrix_by_lane = {lane["lane_id"]: lane for lane in matrix.get("lanes", [])}
    bundle_by_lane = {item["lane_id"]: item for item in bundle.get("lane_files", [])}
    bundle_source = bundle.get("source", {}) if isinstance(bundle.get("source"), dict) else {}
    bundle_source_matches_matrix = refs_match(
        bundle_source.get("benchmark_execution_matrix", ""),
        matrix_path,
    )
    add_check(
        checks,
        "bundle_source_matches_matrix",
        bundle_source_matches_matrix,
        str(bundle_source.get("benchmark_execution_matrix", "")),
    )
    if not bundle_source_matches_matrix:
        blockers.append("benchmark_handoff_bundle_matrix_source_mismatch")

    matrix_ids = set(matrix_by_lane)
    bundle_ids = set(bundle_by_lane)
    ids_match = matrix_ids == bundle_ids
    add_check(checks, "lane_ids_match", ids_match, f"matrix={len(matrix_ids)} bundle={len(bundle_ids)}")
    if not ids_match:
        blockers.append("lane_ids_mismatch")

    manifest_parent = bundle_path.parent
    expected_handoff_paths = {
        resolve_report_path(str(item["path"]), manifest_parent).resolve()
        for item in bundle.get("lane_files", [])
        if isinstance(item, dict) and item.get("path")
    }
    orphan_handoff_files = sorted(
        path.name for path in actual_handoff_files(bundle, manifest_parent).difference(expected_handoff_paths)
    )
    add_check(checks, "no_orphan_handoff_files", not orphan_handoff_files, ", ".join(orphan_handoff_files))
    if orphan_handoff_files:
        blockers.append("orphan_benchmark_handoff_files")

    status_mismatches: list[str] = []
    evidence_mismatches: list[str] = []
    content_mismatches: list[str] = []
    fingerprint_mismatches: list[str] = []
    for lane_id in sorted(matrix_ids.intersection(bundle_ids)):
        lane = matrix_by_lane[lane_id]
        item = bundle_by_lane[lane_id]
        expected_fingerprints = guarded_command_fingerprints(lane["guarded_commands"])
        if lane["current_status"] != item["current_status"]:
            status_mismatches.append(lane_id)
        if lane.get("evidence_status") != item.get("evidence_status"):
            evidence_mismatches.append(f"{lane_id}:evidence_status")
        if lane.get("evidence_usable_for_goal") != item.get("evidence_usable_for_goal"):
            evidence_mismatches.append(f"{lane_id}:evidence_usable_for_goal")
        if lane["scope"] != item["scope"]:
            status_mismatches.append(f"{lane_id}:scope")
        if lane["guarded_commands"].get("execute_guard_env") != item.get("execute_guard_env"):
            status_mismatches.append(f"{lane_id}:execute_guard_env")
        if expected_fingerprints != item.get("guarded_command_fingerprints", []):
            fingerprint_mismatches.append(f"{lane_id}:guarded_command_fingerprints")

        handoff_path = resolve_report_path(str(item["path"]), manifest_parent)
        content = handoff_path.read_text(encoding="utf-8")
        required_fragments = [
            lane["lane_id"],
            lane["title"],
            lane["current_status"],
            lane["scope"],
            lane["parallel_group"],
            lane["claim_boundary"],
            lane["promotion_gate"],
        ]
        validation_command = lane["guarded_commands"].get("validation_command")
        execute_guard_env = lane["guarded_commands"].get("execute_guard_env")
        if validation_command:
            required_fragments.append(validation_command)
        if execute_guard_env:
            required_fragments.append(execute_guard_env)
        required_fragments.extend(fingerprint["command_sha256"] for fingerprint in expected_fingerprints)
        missing_fragments = [fragment for fragment in required_fragments if fragment not in content]
        if missing_fragments:
            content_mismatches.append(f"{lane_id}:{','.join(missing_fragments)}")

    add_check(checks, "lane_status_scope_and_guard_match", not status_mismatches, ", ".join(status_mismatches))
    if status_mismatches:
        blockers.append("lane_status_scope_or_guard_mismatch")
    add_check(checks, "lane_evidence_usability_match", not evidence_mismatches, ", ".join(evidence_mismatches))
    if evidence_mismatches:
        blockers.append("lane_evidence_usability_mismatch")
    add_check(checks, "handoff_content_matches_lanes", not content_mismatches, ", ".join(content_mismatches))
    if content_mismatches:
        blockers.append("handoff_content_mismatch")
    add_check(
        checks,
        "lane_guarded_command_fingerprints_match",
        not fingerprint_mismatches,
        ", ".join(fingerprint_mismatches),
    )
    if fingerprint_mismatches:
        blockers.append("lane_guarded_command_fingerprint_mismatch")

    matrix_status_counts = count_statuses(list(matrix_by_lane.values()), "current_status")
    bundle_status_counts = count_statuses(list(bundle_by_lane.values()), "current_status")
    matrix_evidence_usable_for_goal = sum(
        1 for lane in matrix_by_lane.values() if lane.get("evidence_usable_for_goal") is True
    )
    bundle_evidence_usable_for_goal = sum(
        1 for item in bundle_by_lane.values() if item.get("evidence_usable_for_goal") is True
    )
    matrix_summary_counts = read_status_counts(matrix.get("summary") if isinstance(matrix.get("summary"), dict) else None)
    matrix_source = matrix.get("source", {}) if isinstance(matrix.get("source"), dict) else {}
    matrix_source_summary = (
        matrix_source.get("source_status_summary", {})
        if isinstance(matrix_source.get("source_status_summary"), dict)
        else {}
    )
    matrix_source_counts = read_status_counts(matrix_source_summary, source_suffix=True)
    bundle_summary_counts = read_status_counts(bundle.get("summary") if isinstance(bundle.get("summary"), dict) else None)
    bundle_source_summary = (
        bundle_source.get("source_status_summary", {})
        if isinstance(bundle_source.get("source_status_summary"), dict)
        else {}
    )
    bundle_source_counts = read_status_counts(bundle_source_summary)
    status_rollups = [
        matrix_status_counts,
        bundle_status_counts,
        matrix_summary_counts,
        matrix_source_counts,
        bundle_summary_counts,
        bundle_source_counts,
    ]
    status_rollups_match = all(rollup == matrix_status_counts for rollup in status_rollups)
    status_detail = json.dumps(
        {
            "matrix_lanes": matrix_status_counts,
            "bundle_lane_files": bundle_status_counts,
            "matrix_summary": matrix_summary_counts,
            "matrix_source": matrix_source_counts,
            "bundle_summary": bundle_summary_counts,
            "bundle_source": bundle_source_counts,
        },
        sort_keys=True,
    )
    add_check(checks, "status_rollups_match", status_rollups_match, status_detail)
    if not status_rollups_match:
        blockers.append("benchmark_status_rollup_mismatch")

    matrix_parallel_summary = read_parallel_summary(matrix_source.get("source_parallel_work_summary"))
    bundle_parallel_summary = read_parallel_summary(bundle_source.get("source_parallel_work_summary"))
    upstream_parallel_summary_matches = matrix_parallel_summary is not None and matrix_parallel_summary == bundle_parallel_summary
    upstream_detail = json.dumps(
        {
            "matrix": matrix_parallel_summary,
            "bundle": bundle_parallel_summary,
        },
        sort_keys=True,
    )
    add_check(checks, "upstream_parallel_summary_matches", upstream_parallel_summary_matches, upstream_detail)
    if not upstream_parallel_summary_matches:
        blockers.append("upstream_parallel_summary_mismatch")

    matrix_goal_snapshot = read_goal_snapshot(matrix_source_summary)
    bundle_goal_snapshot = read_goal_snapshot(bundle_source_summary)
    goal_snapshot_matches_matrix = matrix_goal_snapshot is not None and matrix_goal_snapshot == bundle_goal_snapshot
    goal_detail = json.dumps(
        {
            "matrix": matrix_goal_snapshot,
            "bundle": bundle_goal_snapshot,
        },
        sort_keys=True,
    )
    add_check(checks, "goal_snapshot_matches_matrix", goal_snapshot_matches_matrix, goal_detail)
    if not goal_snapshot_matches_matrix:
        blockers.append("goal_snapshot_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): bool(check["passed"]) for check in checks}
    source_status_summary = {
        "benchmark_matrix_validation": matrix_mode,
        "benchmark_handoff_bundle_validation": bundle_mode,
        "matrix_validated": matrix_mode in {"jsonschema+built-in", "built-in"},
        "bundle_validated": bundle_mode in {"jsonschema+built-in", "built-in"},
        "bundle_source_matches_matrix": check_by_name.get("bundle_source_matches_matrix", False),
        "lane_ids_match": check_by_name.get("lane_ids_match", False),
        "lane_status_scope_and_guard_match": check_by_name.get("lane_status_scope_and_guard_match", False),
        "lane_evidence_usability_match": check_by_name.get("lane_evidence_usability_match", False),
        "handoff_content_matches_lanes": check_by_name.get("handoff_content_matches_lanes", False),
        "lane_guarded_command_fingerprints_match": check_by_name.get(
            "lane_guarded_command_fingerprints_match",
            False,
        ),
        "no_orphan_handoff_files": check_by_name.get("no_orphan_handoff_files", False),
        "status_rollups_match": check_by_name.get("status_rollups_match", False),
        "upstream_parallel_summary_matches": check_by_name.get("upstream_parallel_summary_matches", False),
        "goal_snapshot_matches_matrix": check_by_name.get("goal_snapshot_matches_matrix", False),
        "passed_checks": sum(1 for check in checks if check["passed"]),
        "failed_checks": sum(1 for check in checks if not check["passed"]),
        "check_count": len(checks),
        "blocker_count": len(blockers),
        "matrix_lanes": len(matrix_ids),
        "handoff_lane_files": len(bundle_ids),
        "source_mismatches": 0 if bundle_source_matches_matrix else 1,
        "orphan_handoff_files": len(orphan_handoff_files),
        "fingerprint_mismatches": len(fingerprint_mismatches),
        "ready_validation_only": matrix_status_counts["ready_validation_only"],
        "blocked": matrix_status_counts["blocked"],
        "evidence_exists": matrix_status_counts["evidence_exists"],
        "matrix_evidence_usable_for_goal": matrix_evidence_usable_for_goal,
        "handoff_evidence_usable_for_goal": bundle_evidence_usable_for_goal,
        "upstream_ready_validation_only": int(
            (matrix_parallel_summary or {}).get("ready_validation_only_claims", 0)
        ),
        "upstream_blocked": int((matrix_parallel_summary or {}).get("blocked_claims", 0)),
        "goal_complete": bool((matrix_goal_snapshot or {}).get("goal_complete", False)),
        "completion_state": str((matrix_goal_snapshot or {}).get("completion_state", "unknown")),
        "goal_usable_required_evidence": int((matrix_goal_snapshot or {}).get("goal_usable_required_evidence", 0)),
        "goal_required_evidence_total": int((matrix_goal_snapshot or {}).get("goal_required_evidence_total", 0)),
        "next_unproven_requirement_id": str((matrix_goal_snapshot or {}).get("next_unproven_requirement_id", "unknown")),
        "next_unproven_execute_guard_env": str(
            (matrix_goal_snapshot or {}).get("next_unproven_execute_guard_env", "unknown")
        ),
        "consistent": consistent,
    }
    return {
        "api_version": "tamandua.io/ml-benchmark-handoff-consistency/v1",
        "kind": "MLBenchmarkHandoffConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-handoff-consistency",
            "claim_boundary": (
                "No-execution ML benchmark handoff consistency probe only. Does not run launchers, execute commands, "
                "acquire samples, train models, run inference, run benchmarks, or contact services."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "benchmark_execution_matrix": str(matrix_path),
            "benchmark_handoff_bundle": str(bundle_path),
        },
        "summary": {
            "matrix_lanes": len(matrix_ids),
            "handoff_lane_files": len(bundle_ids),
            "source_mismatches": 0 if bundle_source_matches_matrix else 1,
            "orphan_handoff_files": len(orphan_handoff_files),
            "fingerprint_mismatches": len(fingerprint_mismatches),
            "ready_validation_only": matrix_status_counts["ready_validation_only"],
            "blocked": matrix_status_counts["blocked"],
            "evidence_exists": matrix_status_counts["evidence_exists"],
            "matrix_evidence_usable_for_goal": matrix_evidence_usable_for_goal,
            "handoff_evidence_usable_for_goal": bundle_evidence_usable_for_goal,
            "upstream_ready_validation_only": int(
                (matrix_parallel_summary or {}).get("ready_validation_only_claims", 0)
            ),
            "upstream_blocked": int((matrix_parallel_summary or {}).get("blocked_claims", 0)),
            "goal_complete": bool((matrix_goal_snapshot or {}).get("goal_complete", False)),
            "completion_state": str((matrix_goal_snapshot or {}).get("completion_state", "unknown")),
            "goal_usable_required_evidence": int((matrix_goal_snapshot or {}).get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int((matrix_goal_snapshot or {}).get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str((matrix_goal_snapshot or {}).get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(
                (matrix_goal_snapshot or {}).get("next_unproven_execute_guard_env", "unknown")
            ),
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Handoff Consistency",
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
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-benchmark-handoff-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-benchmark-handoff-consistency.md")
    parser.add_argument("--report-id", default="20260604T_ml_benchmark_handoff_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, matrix_path=args.matrix, bundle_path=args.bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_handoff_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
