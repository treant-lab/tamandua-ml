#!/usr/bin/env python3
"""
Generate no-execution handoff files from the ML unblock queue.

The bundle writes one Markdown handoff per unblock item plus a JSON manifest.
It does not execute launchers, publish manifests, acquire samples, train models,
run inference, or contact live services.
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
    ML_UNBLOCK_QUEUE_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_unblock_queue,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260604T-ml-unblock-queue.json"
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS / "20260604T-ml-unblock-queue.handoff"
DEFAULT_MANIFEST = DEFAULT_RUNS / "20260604T-ml-unblock-handoff-bundle.json"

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
    "ml1_candidate:manifest_publish_receipt_incomplete": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
    "ml1_candidate:missing_canonical_dataset_manifest": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
}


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
    return f"{item['unblock_id']}-{safe_slug(item['category'])}-{safe_slug(item['target'])}.md"


def remove_stale_handoffs(output_dir: Path, keep_names: set[str]) -> None:
    for path in output_dir.glob("ml-unblock-*.md"):
        if path.name in keep_names:
            continue
        if path.is_file():
            path.unlink()


def expected_evidence(item: dict[str, Any]) -> str:
    if item["category"] == "dependency":
        readiness = item.get("readiness_blockers") or []
        readiness_paths = readiness_evidence_paths(readiness)
        if readiness:
            base = (
                f"Dependency package `{item['target']}` has `evidence_exists` status in the refreshed ML "
                f"dispatch/status artifacts and clears readiness blocker(s) `{', '.join(readiness)}`."
            )
            if readiness_paths:
                return base + " Required readiness evidence path(s): " + ", ".join(f"`{path}`" for path in readiness_paths)
            return base
        return f"Dependency package `{item['target']}` has `evidence_exists` status in the refreshed ML dispatch/status artifacts."
    if item["category"] == "artifact":
        return f"Required artifact `{item['target']}` exists and validates under its dedicated contract before dependent launch."
    if item["category"] == "env":
        return f"Non-placeholder `{item['target']}` is set in the isolated operator environment before dependent launch."
    return f"Blocker `{item['blocker']}` is resolved and reflected in regenerated ML status evidence."


def readiness_evidence_paths(readiness_blockers: list[str]) -> list[str]:
    evidence = {
        path
        for blocker in readiness_blockers
        for path in READINESS_EVIDENCE_TARGETS.get(blocker, [])
    }
    return sorted(evidence)


def safe_validation_command(item: dict[str, Any]) -> str:
    if item["category"] == "artifact":
        escaped = item["target"].replace("'", "''")
        return f"if (-not (Test-Path '{escaped}')) {{ throw 'Missing required ML artifact: {escaped}' }}; Write-Host 'Artifact exists: {escaped}'"
    if item["category"] == "env":
        env_name = item["target"]
        return f"if (-not $env:{env_name} -or $env:{env_name}.StartsWith('<')) {{ throw 'Missing or placeholder env: {env_name}' }}; Write-Host '{env_name}=present'"
    return (
        "python apps\\tamandua_ml\\scripts\\ml_parallel_work_packages.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        "python apps\\tamandua_ml\\scripts\\ml_unblock_queue.py; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; "
        f"Write-Host 'Recheck dependency blocker: {item['blocker']}'"
    )


def validation_command_sha256(item: dict[str, Any]) -> str:
    return hashlib.sha256(safe_validation_command(item).encode("utf-8")).hexdigest()


def render_item(item: dict[str, Any], queue_path: Path) -> str:
    lines = [
        f"# {item['unblock_id']} {item['category']} handoff",
        "",
        f"Claim: `{item['claim_id']}`",
        f"Package: `{item['package_id']}`",
        f"Wave: `{item['wave']}`",
        f"Owner role: `{item['owner_role']}`",
        f"Parallel group: `{item['parallel_group']}`",
        f"Priority: `{item['priority']}`",
        "",
        "## Claim Boundary",
        "",
        "No-execution unblock handoff. This file coordinates blocker resolution only and does not run acquisition, training, inference, publication, benchmarks, or live services.",
        "",
        "## Source Queue",
        "",
        f"`{display_path(queue_path)}`",
        "",
        "## Blocker",
        "",
        f"- Category: `{item['category']}`",
        f"- Target: `{item['target']}`",
        f"- Status: `{item['blocker_status']}`",
        f"- Raw blocker: `{item['blocker']}`",
    ]
    if item.get("readiness_blockers"):
        lines.append(f"- Readiness blocker(s): `{', '.join(item['readiness_blockers'])}`")
    readiness_paths = readiness_evidence_paths([str(blocker) for blocker in item.get("readiness_blockers", [])])
    if readiness_paths:
        lines.append("- Readiness evidence path(s):")
        lines.extend(f"  - `{path}`" for path in readiness_paths)
    lines.extend([
        "",
        "## Resolution",
        "",
        item["description"],
        "",
        "## Resolution Plan",
        "",
    ])
    plan = item.get("resolution_plan", {})
    if plan:
        lines.extend(
            [
                f"- Kind: `{plan.get('kind')}`",
                f"- Command source: `{plan.get('command_source_package_id')}`",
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
        lines.append("No resolution plan was attached to this queue item.")
    lines.extend([
        "",
        "## Expected Evidence",
        "",
        expected_evidence(item),
        "",
        "## Validation Command",
        "",
        "```powershell",
        safe_validation_command(item),
        "```",
        f"SHA-256: `{validation_command_sha256(item)}`",
    ])
    return "\n".join(lines) + "\n"


def render_readme(report_id: str, queue_path: Path, files: list[dict[str, Any]]) -> str:
    lines = [
        "# ML Unblock Handoff Bundle",
        "",
        f"Report: `{report_id}`",
        f"Source queue: `{display_path(queue_path)}`",
        "",
        "This directory is a no-execution coordination bundle. Each file maps one pending unblock item to an owner role, expected evidence, and a validation-only check.",
        "",
        "## Handoff Files",
        "",
    ]
    for item in files:
        lines.append(
            f"- `{item['unblock_id']}` priority=`{item['priority']}` category=`{item['category']}` "
            f"owner=`{item['owner_role']}` -> `{item['path']}`"
        )
    return "\n".join(lines) + "\n"


def build_bundle(*, report_id: str, queue_path: Path, output_dir: Path) -> dict[str, Any]:
    validation_mode = validate_contract(queue_path, ML_UNBLOCK_QUEUE_SCHEMA, validate_ml_unblock_queue)
    queue = load_json(queue_path)
    queue_source_summary = queue["source"]["source_status_summary"]
    goal_snapshot = {field: queue_source_summary[field] for field in GOAL_STATUS_FIELDS if field in queue_source_summary}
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
                "claim_id": item["claim_id"],
                "package_id": item["package_id"],
                "wave": item["wave"],
                "owner_role": item["owner_role"],
                "parallel_group": item["parallel_group"],
                "category": item["category"],
                "target": item["target"],
                "priority": item["priority"],
                "path": display_path(path),
                "expected_evidence": expected_evidence(item),
                "validation_command": safe_validation_command(item),
                "validation_command_sha256": validation_command_sha256(item),
                "readiness_blockers": item.get("readiness_blockers", []),
                "readiness_evidence_paths": readiness_evidence_paths([str(blocker) for blocker in item.get("readiness_blockers", [])]),
            }
        )

    readme = output_dir / "README.md"
    readme.write_text(render_readme(report_id, queue_path, files), encoding="utf-8")

    return {
        "api_version": "tamandua.io/ml-unblock-handoff-bundle/v1",
        "kind": "MLUnblockHandoffBundle",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-unblock-handoff-bundle",
            "claim_boundary": (
                "No-execution ML unblock handoff bundle only. Markdown files coordinate blocker "
                "resolution and do not execute launchers, acquisition, training, inference, or benchmarks."
            ),
        },
        "source": {
            "unblock_queue": str(queue_path),
            "unblock_queue_validation": validation_mode,
            "source_queue_summary": {
                "queue_items": len(queue["items"]),
                "queue_item_ids": sorted(str(item["unblock_id"]) for item in queue["items"]),
                "unblock_queue_validated": validation_mode == "jsonschema+built-in",
                "source_queue_items": queue_source_summary["queue_items"],
                "pending_items": queue_source_summary["pending_items"],
                "resolved_items": queue_source_summary["resolved_items"],
                "upstream_ready_validation_only": queue_source_summary["upstream_ready_validation_only"],
                "upstream_blocked": queue_source_summary["upstream_blocked"],
                "dependency": queue_source_summary["dependency"],
                "artifact": queue_source_summary["artifact"],
                "env": queue_source_summary["env"],
                "other": queue_source_summary["other"],
                "readiness_blocker_links": queue_source_summary["readiness_blocker_links"],
                "items_from_blocked_claims": queue_source_summary["items_from_blocked_claims"],
                "items_without_command_exposure": queue_source_summary["items_without_command_exposure"],
                "items_with_resolution_command_exposure": queue_source_summary[
                    "items_with_resolution_command_exposure"
                ],
                "items_without_resolution_command_exposure": queue_source_summary[
                    "items_without_resolution_command_exposure"
                ],
                "handoff_files": len(files),
                "readme_written": True,
                "priority_sequence_valid": [item["priority"] for item in files] == list(range(1, len(files) + 1)),
                **goal_snapshot,
            },
        },
        "output_dir": display_path(output_dir),
        "readme": display_path(readme),
        "summary": {
            "total_handoff_files": len(files),
            "upstream_ready_validation_only": queue_source_summary["upstream_ready_validation_only"],
            "upstream_blocked": queue_source_summary["upstream_blocked"],
            "dependency": sum(1 for item in files if item["category"] == "dependency"),
            "artifact": sum(1 for item in files if item["category"] == "artifact"),
            "env": sum(1 for item in files if item["category"] == "env"),
            "other": sum(1 for item in files if item["category"] == "other"),
            "items_from_blocked_claims": queue_source_summary["items_from_blocked_claims"],
            "items_without_command_exposure": queue_source_summary["items_without_command_exposure"],
            "items_with_resolution_command_exposure": queue_source_summary["items_with_resolution_command_exposure"],
            "items_without_resolution_command_exposure": queue_source_summary[
                "items_without_resolution_command_exposure"
            ],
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
    parser.add_argument("--unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-id", default="20260604T_ml_unblock_handoff_bundle")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = build_bundle(report_id=args.report_id, queue_path=args.unblock_queue, output_dir=args.output_dir)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ml_unblock_handoff_bundle=items:{manifest['summary']['total_handoff_files']} json={args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
