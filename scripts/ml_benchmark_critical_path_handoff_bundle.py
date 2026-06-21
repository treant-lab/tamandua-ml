#!/usr/bin/env python3
"""
Generate no-execution handoff files for each ML benchmark critical path step.

The bundle writes one Markdown handoff per critical-path step plus a JSON
manifest. It does not execute launchers, acquire samples, publish manifests,
train models, run inference, run benchmarks, or contact services.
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
    ML_BENCHMARK_CRITICAL_PATH_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_critical_path,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_CRITICAL_PATH = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json"
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff"
DEFAULT_MANIFEST = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-bundle.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")
TOOLCHAIN_TARGETS = {"rustc_below_minimum_for_agent_onnx_parity"}
LATEST_LANE_ROLLUP = "docs\\benchmarks\\runs\\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json"
LATEST_CRITICAL_PATH = "docs\\benchmarks\\runs\\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json"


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
        return path.as_posix()


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "step"


def handoff_filename(step: dict[str, Any]) -> str:
    return f"{int(step['step']):02d}-{safe_slug(step['phase'])}-{safe_slug(step['target'])}.md"


def remove_stale_handoffs(output_dir: Path, keep_names: set[str]) -> None:
    for path in output_dir.glob("[0-9][0-9]-*.md"):
        if path.name in keep_names:
            continue
        if path.is_file():
            path.unlink()


def expected_evidence(step: dict[str, Any]) -> str:
    if step["target"] in TOOLCHAIN_TARGETS:
        return (
            "Agent ONNX parity toolchain reports `rustc --version` >= `1.88.0`, "
            "Wave 2 ML-2/ML-3 readiness is regenerated, and "
            "`rustc_meets_minimum_for_agent_onnx_parity` is true."
        )
    if step["evidence_paths"]:
        return "Expected evidence path(s): " + ", ".join(f"`{path}`" for path in step["evidence_paths"])
    return f"Required non-placeholder input for `{step['target']}` exists in the operator environment."


def evidence_detail_lines(step: dict[str, Any]) -> list[str]:
    lines = []
    for item in step.get("evidence_items", []):
        lines.append(
            f"- `{item['path']}` present=`{item['present']}` "
            f"status=`{item['evidence_status']}` usable_for_goal=`{item['evidence_usable_for_goal']}`"
        )
    return lines or ["- `none`"]


def resolution_plan_lines(step: dict[str, Any]) -> list[str]:
    lines = []
    for plan in step.get("resolution_plans", []):
        lines.append(
            f"- kind=`{plan['kind']}` command_available=`{plan['command_available']}` "
            f"guard=`{plan.get('execute_guard_env')}` source_items=`{','.join(plan.get('source_pending_item_ids', []))}`"
        )
        lines.append(f"  - {plan['operator_note']}")
        if plan.get("validation_command"):
            lines.extend(["", "```powershell", str(plan["validation_command"]), "```"])
        if plan.get("execute_command"):
            lines.extend(
                [
                    "",
                    f"Guarded execute requires `{plan.get('execute_guard_env')}`:",
                    "",
                    "```powershell",
                    str(plan["execute_command"]),
                    "```",
                ]
            )
    return lines or ["- No direct resolution command is exposed for this critical step."]


def validation_command(step: dict[str, Any] | None = None) -> str:
    if step is not None and step["target"] in TOOLCHAIN_TARGETS:
        return (
            "$rustc = rustc --version; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "if ($rustc -notmatch '^rustc\\s+(\\d+)\\.(\\d+)\\.(\\d+)') { throw \"Unable to parse rustc version: $rustc\" }; "
            "$major = [int]$Matches[1]; $minor = [int]$Matches[2]; $patch = [int]$Matches[3]; "
            "if (($major -lt 1) -or ($major -eq 1 -and $minor -lt 88)) { throw \"rustc >= 1.88.0 required for agent ONNX parity; observed $rustc\" }; "
            "python apps\\tamandua_ml\\scripts\\ml_wave2_ml2_ml3_readiness_probe.py; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "python tools\\detection_validation\\validate_ml_contracts.py "
            "--wave2-ml2-ml3-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml2-ml3-readiness-probe.json; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "python apps\\tamandua_ml\\scripts\\ml_benchmark_lane_rollup.py; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "python apps\\tamandua_ml\\scripts\\ml_benchmark_critical_path.py; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "python tools\\detection_validation\\validate_ml_contracts.py "
            f"--ml-benchmark-critical-path {LATEST_CRITICAL_PATH} "
            f"--ml-benchmark-lane-rollup {LATEST_LANE_ROLLUP}"
        )
    return (
        "python apps\\tamandua_ml\\scripts\\ml_benchmark_lane_rollup.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        "python apps\\tamandua_ml\\scripts\\ml_benchmark_critical_path.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        "python tools\\detection_validation\\validate_ml_contracts.py "
        f"--ml-benchmark-critical-path {LATEST_CRITICAL_PATH} "
        f"--ml-benchmark-lane-rollup {LATEST_LANE_ROLLUP}"
    )


def validation_command_sha256(step: dict[str, Any] | None = None) -> str:
    return hashlib.sha256(validation_command(step).encode("utf-8")).hexdigest()


def read_category_counts(summary: dict[str, Any], field: str) -> dict[str, int]:
    values = summary.get(field, {}) if isinstance(summary.get(field), dict) else {}
    return {category: int(values.get(category, 0)) for category in CATEGORY_NAMES}


def goal_snapshot_from_critical_path(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("source", {}).get("source_status_summary", {})
    if not isinstance(summary, dict):
        raise ValueError("benchmark critical path source_status_summary must be an object")
    return {
        "goal_complete": bool(summary["goal_complete"]),
        "completion_state": str(summary["completion_state"]),
        "goal_missing_requirements": int(summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": summary["missing_requirement_ids"],
        "evidence_status_summary": summary["evidence_status_summary"],
        "next_unproven_requirement": summary["next_unproven_requirement"],
    }


def render_step(step: dict[str, Any], critical_path: Path) -> str:
    lines = [
        f"# Critical Step {step['step']}: {step['target']}",
        "",
        f"Phase: `{step['phase']}`",
        f"Category: `{step['category']}`",
        f"Target: `{step['target']}`",
        f"Impacted lanes: {', '.join(f'`{lane}`' for lane in step['impacted_lanes'])}",
        f"Pending items: {', '.join(f'`{item}`' for item in step['pending_item_ids'])}",
        "",
        "## Claim Boundary",
        "",
        "No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.",
        "",
        "## Source",
        "",
        f"`{display_path(critical_path)}`",
        "",
        "## Why Now",
        "",
        step["why_now"],
        "",
        "## Expected Evidence",
        "",
        expected_evidence(step),
        "",
        "## Evidence Status",
        "",
        *evidence_detail_lines(step),
        "",
        "## Resolution Plan",
        "",
        *resolution_plan_lines(step),
        "",
        "## Validation Command",
        "",
        "```powershell",
        validation_command(step),
        "```",
        f"SHA-256: `{validation_command_sha256(step)}`",
    ]
    return "\n".join(lines) + "\n"


def render_readme(report_id: str, critical_path: Path, files: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Critical Path Handoffs",
        "",
        f"Report: `{report_id}`",
        f"Source critical path: `{display_path(critical_path)}`",
        "",
        "This directory is a no-execution coordination bundle. Follow files in numeric order; each one maps a critical-path step to expected evidence and validation-only checks.",
        "",
        "## Upstream Work Summary",
        "",
        f"- `upstream_ready_validation_only`: `{summary['upstream_ready_validation_only']}`",
        f"- `upstream_blocked`: `{summary['upstream_blocked']}`",
        "",
        "## Handoff Files",
        "",
    ]
    for item in files:
        lines.append(
            f"- `{item['step']:02d}` phase=`{item['phase']}` target=`{item['target']}` "
            f"lanes={','.join(item['impacted_lanes'])} "
            f"resolution_commands=`{item['resolution_command_available_count']}` "
            f"evidence_usable_for_goal=`{item['evidence_usable_for_goal']}` -> `{item['path']}`"
        )
    return "\n".join(lines) + "\n"


def build_bundle(*, report_id: str, critical_path: Path, output_dir: Path) -> dict[str, Any]:
    validation_mode = validate_contract(critical_path, ML_BENCHMARK_CRITICAL_PATH_SCHEMA, validate_ml_benchmark_critical_path)
    report = load_json(critical_path)
    goal_snapshot = goal_snapshot_from_critical_path(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames = {handoff_filename(step) for step in report["critical_path"]}
    remove_stale_handoffs(output_dir, expected_filenames)

    files: list[dict[str, Any]] = []
    for step in report["critical_path"]:
        path = output_dir / handoff_filename(step)
        path.write_text(render_step(step, critical_path), encoding="utf-8")
        files.append(
            {
                "step": int(step["step"]),
                "phase": step["phase"],
                "category": step["category"],
                "pending_by_category": step.get("pending_by_category", {category: 0 for category in CATEGORY_NAMES}),
                "target": step["target"],
                "pending_item_ids": step["pending_item_ids"],
                "impacted_lanes": step["impacted_lanes"],
                "path": display_path(path),
                "expected_evidence": expected_evidence(step),
                "evidence_items": step.get("evidence_items", []),
                "evidence_item_count": int(step.get("evidence_item_count", 0)),
                "evidence_usable_for_goal": int(step.get("evidence_usable_for_goal", 0)),
                "resolution_plans": step.get("resolution_plans", []),
                "resolution_plan_count": int(step.get("resolution_plan_count", 0)),
                "resolution_command_available_count": int(step.get("resolution_command_available_count", 0)),
                "validation_command": validation_command(step),
                "validation_command_sha256": validation_command_sha256(step),
            }
        )

    source_steps = [int(step["step"]) for step in report["critical_path"]]
    report_summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    pending_by_category = read_category_counts(report_summary, "pending_by_category")
    resolved_by_category = read_category_counts(report_summary, "resolved_by_category")
    upstream_ready_validation_only = int(report_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(report_summary.get("upstream_blocked", 0))
    upstream_summary = {
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
    }
    readme = output_dir / "README.md"
    readme.write_text(render_readme(report_id, critical_path, files, upstream_summary), encoding="utf-8")
    source_pending_ids = sorted({str(item_id) for step in report["critical_path"] for item_id in step["pending_item_ids"]})
    handoff_pending_ids = sorted({str(item_id) for item in files for item_id in item["pending_item_ids"]})
    impacted_lane_ids = sorted({str(lane) for item in files for lane in item["impacted_lanes"]})
    validation_commands = [str(item["validation_command"]) for item in files]
    return {
        "api_version": "tamandua.io/ml-benchmark-critical-path-handoff-bundle/v1",
        "kind": "MLBenchmarkCriticalPathHandoffBundle",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-critical-path-handoff-bundle",
            "claim_boundary": (
                "No-execution ML benchmark critical path handoff bundle only. Markdown files coordinate blocker "
                "resolution and do not execute launchers, acquisition, publication, training, inference, or benchmarks."
            ),
        },
        "source": {
            "benchmark_critical_path": str(critical_path),
            "benchmark_critical_path_validation": validation_mode,
            "source_critical_path_summary": {
                "benchmark_critical_path_validated": validation_mode in {"jsonschema+built-in", "built-in"},
                "steps": len(report["critical_path"]),
                "step_ids": source_steps,
                "handoff_files": len(files),
                "readme_written": readme.exists(),
                "pending_items_covered": len(source_pending_ids),
                "pending_by_category": pending_by_category,
                "resolved_by_category": resolved_by_category,
                "upstream_ready_validation_only": upstream_ready_validation_only,
                "upstream_blocked": upstream_blocked,
                "pending_item_ids": source_pending_ids,
                "handoff_pending_item_ids": handoff_pending_ids,
                "lanes_impacted": len(impacted_lane_ids),
                "impacted_lane_ids": impacted_lane_ids,
                "phase_count": len({str(item["phase"]) for item in files}),
                "validation_command_count": len(validation_commands),
                "validation_commands_are_validation_only": all("-Execute" not in command for command in validation_commands),
                "resolution_plan_count": sum(int(item["resolution_plan_count"]) for item in files),
                "resolution_command_available_count": sum(
                    int(item["resolution_command_available_count"]) for item in files
                ),
                "handoff_files_with_resolution_command": sum(
                    1 for item in files if int(item["resolution_command_available_count"]) > 0
                ),
                "evidence_item_count": sum(int(item["evidence_item_count"]) for item in files),
                "evidence_usable_for_goal": sum(int(item["evidence_usable_for_goal"]) for item in files),
                **goal_snapshot,
            },
        },
        "output_dir": display_path(output_dir),
        "readme": display_path(readme),
        "summary": {
            "total_handoff_files": len(files),
            "pending_items_covered": sum(len(item["pending_item_ids"]) for item in files),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "lanes_impacted": len({lane for item in files for lane in item["impacted_lanes"]}),
            "resolution_plan_count": sum(int(item["resolution_plan_count"]) for item in files),
            "resolution_command_available_count": sum(
                int(item["resolution_command_available_count"]) for item in files
            ),
            "handoff_files_with_resolution_command": sum(
                1 for item in files if int(item["resolution_command_available_count"]) > 0
            ),
            "evidence_item_count": sum(int(item["evidence_item_count"]) for item in files),
            "evidence_usable_for_goal": sum(int(item["evidence_usable_for_goal"]) for item in files),
            "goal_complete": goal_snapshot["goal_complete"],
            "completion_state": goal_snapshot["completion_state"],
            "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
            "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
            "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
        },
        "handoff_files": files,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critical-path", type=Path, default=DEFAULT_CRITICAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-id", default="20260620T2015Z_ml_benchmark_critical_path_handoff_bundle_contract_packets")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = build_bundle(report_id=args.report_id, critical_path=args.critical_path, output_dir=args.output_dir)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ml_benchmark_critical_path_handoff_bundle=steps:{manifest['summary']['total_handoff_files']} json={args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
