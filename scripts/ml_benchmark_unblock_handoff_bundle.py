#!/usr/bin/env python3
"""
Generate no-execution handoff files from the ML benchmark unblock queue.

The bundle writes one Markdown handoff per benchmark lane unblock item plus a
JSON manifest. It does not execute launchers, acquire samples, publish
manifests, train models, run inference, run benchmarks, or contact services.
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
    ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_unblock_queue,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-queue.json"
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-queue.handoff"
DEFAULT_MANIFEST = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-bundle.json"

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

READINESS_EVIDENCE_TARGETS = {
    "manifest_publish_receipt_incomplete": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
    "missing_canonical_dataset_manifest": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
}


TOOLCHAIN_TARGETS = {"rustc_below_minimum_for_agent_onnx_parity"}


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
    return slug or "item"


def handoff_filename(item: dict[str, Any]) -> str:
    return f"{item['unblock_id']}-{safe_slug(item['lane_id'])}-{safe_slug(item['category'])}-{safe_slug(item['target'])}.md"


def remove_stale_handoffs(output_dir: Path, keep_names: set[str]) -> None:
    for path in output_dir.glob("ml-benchmark-unblock-*.md"):
        if path.name in keep_names:
            continue
        if path.is_file():
            path.unlink()


def readiness_evidence_paths(item: dict[str, Any]) -> list[str]:
    evidence = set(READINESS_EVIDENCE_TARGETS.get(str(item["target"]), []))
    evidence.update(READINESS_EVIDENCE_TARGETS.get(str(item["blocker"]), []))
    return sorted(evidence)


def expected_evidence(item: dict[str, Any]) -> str:
    readiness_paths = readiness_evidence_paths(item)
    if item["target"] in TOOLCHAIN_TARGETS or item["blocker"] in TOOLCHAIN_TARGETS:
        return (
            "Agent ONNX parity toolchain reports `rustc --version` >= `1.88.0`, "
            "Wave 2 ML-2/ML-3 readiness is regenerated, and "
            "`rustc_meets_minimum_for_agent_onnx_parity` is true."
        )
    if item["category"] == "dependency":
        base = f"Upstream dependency blocker `{item['target']}` is cleared in refreshed benchmark readiness evidence."
        if readiness_paths:
            return base + " Required readiness evidence path(s): " + ", ".join(f"`{path}`" for path in readiness_paths)
        return base
    if item["category"] == "artifact":
        base = f"Benchmark evidence for `{item['target']}` exists and the lane handoff `{item['handoff_ref']}` can be refreshed."
        if readiness_paths:
            return base + " Required readiness evidence path(s): " + ", ".join(f"`{path}`" for path in readiness_paths)
        return base
    if item["category"] == "env":
        return f"Non-placeholder `{item['target']}` is set in the isolated operator environment before the lane launcher runs."
    return f"Benchmark blocker `{item['blocker']}` is resolved and reflected in regenerated benchmark matrix evidence."


def validation_command(item: dict[str, Any]) -> str:
    if item["category"] == "env":
        env_name = item["target"]
        return f"if (-not $env:{env_name} -or $env:{env_name}.StartsWith('<')) {{ throw 'Missing or placeholder env: {env_name}' }}; Write-Host '{env_name}=present'"
    if item["target"] in TOOLCHAIN_TARGETS or item["blocker"] in TOOLCHAIN_TARGETS:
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
            "python apps\\tamandua_ml\\scripts\\ml_benchmark_execution_matrix.py; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "python apps\\tamandua_ml\\scripts\\ml_benchmark_handoff_bundle.py; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            "python apps\\tamandua_ml\\scripts\\ml_benchmark_handoff_consistency.py; "
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
            f"Write-Host 'Recheck benchmark blocker: {item['blocker']}'"
        )
    return (
        "python apps\\tamandua_ml\\scripts\\ml_benchmark_execution_matrix.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        "python apps\\tamandua_ml\\scripts\\ml_benchmark_handoff_bundle.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        "python apps\\tamandua_ml\\scripts\\ml_benchmark_handoff_consistency.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        f"Write-Host 'Recheck benchmark blocker: {item['blocker']}'"
    )


def validation_command_sha256(item: dict[str, Any]) -> str:
    return hashlib.sha256(validation_command(item).encode("utf-8")).hexdigest()


def render_item(item: dict[str, Any], queue_path: Path) -> str:
    lines = [
        f"# {item['unblock_id']} {item['lane_id']} benchmark unblock",
        "",
        f"Lane: `{item['lane_id']}`",
        f"Scope: `{item['scope']}`",
        f"Parallel group: `{item['parallel_group']}`",
        f"Priority: `{item['priority']}`",
        "",
        "## Claim Boundary",
        "",
        "No-execution benchmark unblock handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.",
        "",
        "## Source Queue",
        "",
        f"`{display_path(queue_path)}`",
        "",
        "## Blocker",
        "",
        f"- Category: `{item['category']}`",
        f"- Target: `{item['target']}`",
        f"- Raw blocker: `{item['blocker']}`",
        f"- Lane handoff: `{item['handoff_ref']}`",
    ]
    readiness_paths = readiness_evidence_paths(item)
    if readiness_paths:
        lines.append("- Readiness evidence path(s):")
        lines.extend(f"  - `{path}`" for path in readiness_paths)
    lines.extend(
        [
            "",
            "## Resolution",
            "",
            item["description"],
        ]
    )
    plan = item.get("resolution_plan", {})
    lines.extend(["", "## Resolution Plan", ""])
    if plan:
        lines.extend(
            [
                f"- Kind: `{plan.get('kind')}`",
                f"- Command available: `{plan.get('command_available')}`",
                f"- Execute guard: `{plan.get('execute_guard_env')}`",
                f"- Note: {plan.get('operator_note')}",
            ]
        )
        if plan.get("validation_command"):
            lines.extend(
                [
                    "",
                    "Validation-only dependency command:",
                    "",
                    "```powershell",
                    str(plan["validation_command"]),
                    "```",
                ]
            )
        if plan.get("execute_command"):
            lines.extend(
                [
                    "",
                    "Guarded dependency execute command:",
                    "",
                    "```powershell",
                    str(plan["execute_command"]),
                    "```",
                ]
            )
    else:
        lines.append("No resolution plan was attached to this benchmark unblock item.")
    lines.extend(
        [
            "",
            "## Expected Evidence",
            "",
            expected_evidence(item),
            "",
            "## Validation Command",
            "",
            "```powershell",
            validation_command(item),
            "```",
            f"SHA-256: `{validation_command_sha256(item)}`",
        ]
    )
    return "\n".join(lines) + "\n"


def render_readme(
    report_id: str,
    queue_path: Path,
    files: list[dict[str, Any]],
    upstream_summary: dict[str, int],
    goal_snapshot: dict[str, Any],
) -> str:
    lines = [
        "# ML Benchmark Unblock Handoff Bundle",
        "",
        f"Report: `{report_id}`",
        f"Source queue: `{display_path(queue_path)}`",
        "",
        "This directory is a no-execution coordination bundle. Each file maps one benchmark-lane blocker to expected evidence and a validation-only check.",
        "",
        "## Upstream Parallel Work",
        "",
        f"- `upstream_ready_validation_only`: `{upstream_summary['upstream_ready_validation_only']}`",
        f"- `upstream_blocked`: `{upstream_summary['upstream_blocked']}`",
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
        "## Handoff Files",
        "",
    ]
    for item in files:
        lines.append(
            f"- `{item['unblock_id']}` priority=`{item['priority']}` lane=`{item['lane_id']}` "
            f"category=`{item['category']}` -> `{item['path']}`"
        )
    return "\n".join(lines) + "\n"


def build_bundle(*, report_id: str, queue_path: Path, output_dir: Path) -> dict[str, Any]:
    validation_mode = validate_contract(queue_path, ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA, validate_ml_benchmark_unblock_queue)
    queue = load_json(queue_path)
    queue_summary = queue.get("summary", {}) if isinstance(queue.get("summary"), dict) else {}
    queue_source_summary = queue.get("source", {}).get("source_status_summary", {})
    if not isinstance(queue_source_summary, dict):
        queue_source_summary = {}
    goal_snapshot = {field: queue_source_summary[field] for field in GOAL_STATUS_FIELDS if field in queue_source_summary}
    upstream_summary = {
        "upstream_ready_validation_only": int(queue_summary.get("upstream_ready_validation_only", 0)),
        "upstream_blocked": int(queue_summary.get("upstream_blocked", 0)),
        "items_with_resolution_command_exposure": int(queue_summary.get("items_with_resolution_command_exposure", 0)),
        "items_without_resolution_command_exposure": int(queue_summary.get("items_without_resolution_command_exposure", 0)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames = {handoff_filename(item) for item in queue["items"]}
    remove_stale_handoffs(output_dir, expected_filenames)

    files: list[dict[str, Any]] = []
    for item in queue["items"]:
        path = output_dir / handoff_filename(item)
        path.write_text(render_item(item, queue_path), encoding="utf-8")
        files.append(
            {
                "unblock_id": item["unblock_id"],
                "lane_id": item["lane_id"],
                "scope": item["scope"],
                "parallel_group": item["parallel_group"],
                "category": item["category"],
                "target": item["target"],
                "priority": item["priority"],
                "path": display_path(path),
                "expected_evidence": expected_evidence(item),
                "validation_command": validation_command(item),
                "validation_command_sha256": validation_command_sha256(item),
                "readiness_evidence_paths": readiness_evidence_paths(item),
            }
        )

    readme = output_dir / "README.md"
    readme.write_text(render_readme(report_id, queue_path, files, upstream_summary, goal_snapshot), encoding="utf-8")
    category_counts = {
        "dependency": sum(1 for item in files if item["category"] == "dependency"),
        "artifact": sum(1 for item in files if item["category"] == "artifact"),
        "env": sum(1 for item in files if item["category"] == "env"),
        "other": sum(1 for item in files if item["category"] == "other"),
    }
    source_status_summary = {
        "benchmark_unblock_queue_validated": validation_mode in {"jsonschema+built-in", "built-in"},
        "source_queue_items": len(queue["items"]),
        "source_queue_item_ids": sorted(str(item["unblock_id"]) for item in queue["items"]),
        "readme_written": readme.exists(),
        "handoff_files_written": sum(1 for item in files if (ROOT / item["path"]).exists() or Path(item["path"]).exists()),
        "dependency": category_counts["dependency"],
        "artifact": category_counts["artifact"],
        "env": category_counts["env"],
        "other": category_counts["other"],
        "validation_command_count": sum(1 for item in files if item["validation_command"]),
        "validation_only_commands": sum(1 for item in files if "-Execute" not in item["validation_command"]),
        "wave1_evidence_items": sum(1 for item in files if item["readiness_evidence_paths"]),
        "upstream_ready_validation_only": upstream_summary["upstream_ready_validation_only"],
        "upstream_blocked": upstream_summary["upstream_blocked"],
        "items_with_resolution_command_exposure": upstream_summary["items_with_resolution_command_exposure"],
        "items_without_resolution_command_exposure": upstream_summary["items_without_resolution_command_exposure"],
        **goal_snapshot,
    }
    return {
        "api_version": "tamandua.io/ml-benchmark-unblock-handoff-bundle/v1",
        "kind": "MLBenchmarkUnblockHandoffBundle",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-unblock-handoff-bundle",
            "claim_boundary": (
                "No-execution ML benchmark unblock handoff bundle only. Markdown files coordinate blocker "
                "resolution and do not execute launchers, acquisition, publication, training, inference, or benchmarks."
            ),
        },
        "source": {
            "benchmark_unblock_queue": str(queue_path),
            "benchmark_unblock_queue_validation": validation_mode,
            "source_queue_summary": {
                "queue_items": len(queue["items"]),
                "queue_item_ids": sorted(str(item["unblock_id"]) for item in queue["items"]),
            },
            "source_status_summary": source_status_summary,
        },
        "output_dir": display_path(output_dir),
        "readme": display_path(readme),
        "summary": {
            "total_handoff_files": len(files),
            "dependency": category_counts["dependency"],
            "artifact": category_counts["artifact"],
            "env": category_counts["env"],
            "other": category_counts["other"],
            "upstream_ready_validation_only": upstream_summary["upstream_ready_validation_only"],
            "upstream_blocked": upstream_summary["upstream_blocked"],
            "validation_command_count": source_status_summary["validation_command_count"],
            "validation_only_commands": source_status_summary["validation_only_commands"],
            "items_with_resolution_command_exposure": upstream_summary["items_with_resolution_command_exposure"],
            "items_without_resolution_command_exposure": upstream_summary["items_without_resolution_command_exposure"],
            "goal_complete": bool(goal_snapshot.get("goal_complete", False)),
            "completion_state": str(goal_snapshot.get("completion_state", "unknown")),
            "goal_snapshot_anchor_check_passed": bool(goal_snapshot.get("goal_snapshot_anchor_check_passed", False)),
            "goal_usable_required_evidence": int(goal_snapshot.get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int(goal_snapshot.get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str(goal_snapshot.get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(goal_snapshot.get("next_unproven_execute_guard_env", "unknown")),
        },
        "handoff_files": files,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-id", default="20260604T_ml_benchmark_unblock_handoff_bundle")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = build_bundle(report_id=args.report_id, queue_path=args.benchmark_unblock_queue, output_dir=args.output_dir)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ml_benchmark_unblock_handoff_bundle=items:{manifest['summary']['total_handoff_files']} json={args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
