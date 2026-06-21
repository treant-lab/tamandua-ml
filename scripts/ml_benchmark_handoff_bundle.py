#!/usr/bin/env python3
"""
Generate no-execution benchmark lane handoffs from the ML benchmark matrix.

The bundle writes one Markdown handoff per ML benchmark lane plus a JSON
manifest. It does not acquire samples, train models, export ONNX, run
inference, execute launchers, run benchmarks, or contact live services.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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
    ContractError,
    validate_contract,
    validate_ml_benchmark_execution_matrix,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MATRIX = DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.json"
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.handoff"
DEFAULT_MANIFEST = DEFAULT_RUNS / "20260604T-ml-benchmark-handoff-bundle.json"


GOAL_STATUS_FIELDS = [
    "goal_complete",
    "completion_state",
    "goal_snapshot_anchor_check_passed",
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


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def lane_filename(lane_id: str, title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return f"{lane_id.lower()}-{slug}.md"


def remove_stale_handoffs(output_dir: Path, keep_names: set[str]) -> None:
    for path in output_dir.glob("ml-*.md"):
        if path.name in keep_names:
            continue
        if path.is_file():
            path.unlink()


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


def render_lane(lane: dict[str, Any], matrix_path: Path) -> str:
    commands = lane["guarded_commands"]
    fingerprints = {item["name"]: item["command_sha256"] for item in guarded_command_fingerprints(commands)}
    lines = [
        f"# {lane['lane_id']}: {lane['title']}",
        "",
        f"Status: `{lane['current_status']}`",
        f"Evidence status: `{lane.get('evidence_status', 'unknown')}`",
        f"Evidence usable for goal: `{lane.get('evidence_usable_for_goal', False)}`",
        f"Scope: `{lane['scope']}`",
        f"Parallel group: `{lane['parallel_group']}`",
        "",
        "## Claim Boundary",
        "",
        lane["claim_boundary"],
        "",
        "## Source Matrix",
        "",
        f"`{display_path(matrix_path)}`",
        "",
        "## Dependencies",
        "",
    ]
    dependencies = lane.get("dependencies") or []
    lines.extend(f"- `{dependency}`" for dependency in dependencies) if dependencies else lines.append("- `none`")
    lines.extend(["", "## Required Evidence", ""])
    for item in lane.get("required_evidence") or []:
        lines.append(f"- `{item}`")
    lines.extend(["", "## Current Evidence", ""])
    evidence = lane.get("current_evidence") or []
    if evidence:
        for item in evidence:
            lines.append(
                f"- `{item['name']}` exists=`{item['exists']}` "
                f"evidence_status=`{item.get('evidence_status', 'unknown')}` "
                f"usable_for_goal=`{item.get('evidence_usable_for_goal', False)}` "
                f"path=`{item['path']}` claim=`{item['claim']}`"
            )
    else:
        lines.append("- `none`")
    lines.extend(["", "## Blockers", ""])
    blockers = lane.get("blockers") or []
    lines.extend(f"- `{blocker}`" for blocker in blockers) if blockers else lines.append("- `none`")
    lines.extend(["", "## Validation Command", ""])
    if commands.get("validation_command"):
        lines.extend(["```powershell", commands["validation_command"], "```"])
        lines.append(f"SHA-256: `{fingerprints['validation_command']}`")
    else:
        lines.append("No validation-only command is currently exposed for this lane.")
    lines.extend(["", "## Execute Command", ""])
    if commands.get("execute_command"):
        lines.append(f"Guard env: `{commands['execute_guard_env']}`")
        lines.extend(["", "```powershell", commands["execute_command"], "```"])
        lines.append(f"SHA-256: `{fingerprints['execute_command']}`")
    else:
        lines.append("No execute command is currently exposed for this lane.")
    lines.extend(["", "## Promotion Gate", "", lane["promotion_gate"], ""])
    return "\n".join(lines)


def render_readme(
    report_id: str,
    matrix_path: Path,
    lane_files: list[dict[str, Any]],
    upstream_summary: dict[str, Any],
    goal_snapshot: dict[str, Any],
) -> str:
    lines = [
        "# ML Benchmark Handoff Bundle",
        "",
        f"Report: `{report_id}`",
        f"Source matrix: `{display_path(matrix_path)}`",
        "",
        "This directory is a no-execution coordination bundle for benchmark lane ownership. Existing smoke evidence is not production-quality evidence.",
        "",
        "## Upstream Parallel Work",
        "",
        f"- `ready_validation_only_claims`: `{upstream_summary.get('ready_validation_only_claims', 0)}`",
        f"- `blocked_claims`: `{upstream_summary.get('blocked_claims', 0)}`",
        f"- `ready_validation_only_claim_ids`: `{', '.join(upstream_summary.get('ready_validation_only_claim_ids') or []) or 'none'}`",
        "",
        "## Goal Completion Snapshot",
        "",
        f"- `goal_complete`: `{goal_snapshot.get('goal_complete', False)}`",
        f"- `completion_state`: `{goal_snapshot.get('completion_state', 'unknown')}`",
        f"- `goal_usable_required_evidence`: `{goal_snapshot.get('goal_usable_required_evidence', 0)}`",
        f"- `goal_required_evidence_total`: `{goal_snapshot.get('goal_required_evidence_total', 0)}`",
        f"- `next_unproven_requirement_id`: `{goal_snapshot.get('next_unproven_requirement_id', 'unknown')}`",
        f"- `next_unproven_execute_guard_env`: `{goal_snapshot.get('next_unproven_execute_guard_env', 'unknown')}`",
        "",
        "## Lane Files",
        "",
    ]
    for item in lane_files:
        lines.append(
            f"- `{item['lane_id']}`: `{item['current_status']}` scope=`{item['scope']}` "
            f"evidence_status=`{item['evidence_status']}` usable_for_goal=`{item['evidence_usable_for_goal']}` -> `{item['path']}`"
        )
    lines.append("")
    return "\n".join(lines)


def build_bundle(*, report_id: str, matrix_path: Path, output_dir: Path) -> dict[str, Any]:
    validation_mode = validate_contract(
        matrix_path,
        ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA,
        validate_ml_benchmark_execution_matrix,
    )
    matrix = load_json(matrix_path)
    upstream_summary = matrix.get("source", {}).get("source_parallel_work_summary", {})
    if not isinstance(upstream_summary, dict):
        upstream_summary = {}
    matrix_source_summary = matrix.get("source", {}).get("source_status_summary", {})
    if not isinstance(matrix_source_summary, dict):
        matrix_source_summary = {}
    goal_snapshot = {field: matrix_source_summary[field] for field in GOAL_STATUS_FIELDS if field in matrix_source_summary}
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames = {lane_filename(lane["lane_id"], lane["title"]) for lane in matrix["lanes"]}
    remove_stale_handoffs(output_dir, expected_filenames)

    lane_files: list[dict[str, Any]] = []
    for lane in matrix["lanes"]:
        path = output_dir / lane_filename(lane["lane_id"], lane["title"])
        path.write_text(render_lane(lane, matrix_path), encoding="utf-8")
        commands = lane["guarded_commands"]
        lane_files.append(
            {
                "lane_id": lane["lane_id"],
                "scope": lane["scope"],
                "current_status": lane["current_status"],
                "evidence_status": lane["evidence_status"],
                "evidence_usable_for_goal": lane["evidence_usable_for_goal"],
                "path": display_path(path),
                "validation_command_present": bool(commands.get("validation_command")),
                "execute_guard_env": commands.get("execute_guard_env"),
                "guarded_command_fingerprints": guarded_command_fingerprints(commands),
            }
        )

    readme = output_dir / "README.md"
    readme.write_text(render_readme(report_id, matrix_path, lane_files, upstream_summary, goal_snapshot), encoding="utf-8")
    status_counts = {
        "evidence_exists": sum(1 for item in lane_files if item["current_status"] == "evidence_exists"),
        "ready_validation_only": sum(1 for item in lane_files if item["current_status"] == "ready_validation_only"),
        "blocked": sum(1 for item in lane_files if str(item["current_status"]).startswith("blocked_")),
    }
    source_status_summary = {
        "matrix_validated": validation_mode in {"jsonschema+built-in", "built-in"},
        "source_matrix_lanes": len(matrix["lanes"]),
        "source_matrix_lane_ids": sorted(str(lane["lane_id"]) for lane in matrix["lanes"]),
        "readme_written": readme.exists(),
        "lane_files_written": sum(1 for item in lane_files if (ROOT / item["path"]).exists() or Path(item["path"]).exists()),
        "validation_command_lanes": sum(1 for item in lane_files if item["validation_command_present"]),
        "execute_guard_lanes": sum(1 for item in lane_files if item["execute_guard_env"]),
        "evidence_exists": status_counts["evidence_exists"],
        "evidence_usable_for_goal": sum(1 for item in lane_files if item["evidence_usable_for_goal"] is True),
        "ready_validation_only": status_counts["ready_validation_only"],
        "blocked": status_counts["blocked"],
        **goal_snapshot,
    }

    return {
        "api_version": "tamandua.io/ml-benchmark-handoff-bundle/v1",
        "kind": "MLBenchmarkHandoffBundle",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-handoff-bundle",
            "claim_boundary": (
                "No-execution ML benchmark handoff bundle only. Markdown files are coordination aids and "
                "do not execute launchers, acquire samples, train models, run inference, run benchmarks, or contact services."
            ),
        },
        "source": {
            "benchmark_execution_matrix": str(matrix_path),
            "benchmark_execution_matrix_validation": validation_mode,
            "source_matrix_summary": {
                "lanes": len(matrix["lanes"]),
                "lane_ids": sorted(str(lane["lane_id"]) for lane in matrix["lanes"]),
            },
            "source_status_summary": source_status_summary,
            "source_parallel_work_summary": upstream_summary,
        },
        "output_dir": display_path(output_dir),
        "readme": display_path(readme),
        "lane_files": lane_files,
        "summary": {
            "total_lane_files": len(lane_files),
            "evidence_exists": status_counts["evidence_exists"],
            "evidence_usable_for_goal": sum(1 for item in lane_files if item["evidence_usable_for_goal"] is True),
            "ready_validation_only": status_counts["ready_validation_only"],
            "blocked": status_counts["blocked"],
            "upstream_ready_validation_only": int(upstream_summary.get("ready_validation_only_claims", 0)),
            "upstream_blocked": int(upstream_summary.get("blocked_claims", 0)),
            "goal_complete": bool(goal_snapshot.get("goal_complete", False)),
            "completion_state": str(goal_snapshot.get("completion_state", "unknown")),
            "goal_snapshot_anchor_check_passed": bool(goal_snapshot.get("goal_snapshot_anchor_check_passed", False)),
            "goal_usable_required_evidence": int(goal_snapshot.get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int(goal_snapshot.get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str(goal_snapshot.get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(goal_snapshot.get("next_unproven_execute_guard_env", "unknown")),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-id", default="20260604T_ml_benchmark_handoff_bundle")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = build_bundle(report_id=args.report_id, matrix_path=args.matrix, output_dir=args.output_dir)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ml_benchmark_handoff_bundle=lanes:{manifest['summary']['total_lane_files']} json={args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
