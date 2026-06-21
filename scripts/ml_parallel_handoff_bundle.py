#!/usr/bin/env python3
"""
Generate a no-execution handoff bundle from ML parallel work packages.

The bundle writes one Markdown handoff per claim plus a JSON manifest. It does
not execute validation commands, launchers, acquisition, training, inference,
or benchmarks.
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
    ML_PARALLEL_WORK_PACKAGES_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_parallel_work_packages,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_DISPATCH = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json"
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.handoff"
DEFAULT_MANIFEST = DEFAULT_RUNS / "20260604T-ml-parallel-handoff-bundle.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")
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


def claim_filename(claim_id: str) -> str:
    return f"{claim_id.replace('_', '-')}.md"


def remove_stale_handoffs(output_dir: Path, keep_names: set[str]) -> None:
    for path in output_dir.glob("ml-*.md"):
        if path.name in keep_names:
            continue
        if path.is_file():
            path.unlink()


def blocked_category(claim_status: str) -> str | None:
    if claim_status == "blocked_dependency":
        return "dependency"
    if claim_status == "blocked_artifact":
        return "artifact"
    if claim_status == "blocked_env":
        return "env"
    if claim_status.startswith("blocked_"):
        return "other"
    return None


def read_category_counts(summary: dict[str, Any], field: str) -> dict[str, int]:
    values = summary.get(field, {}) if isinstance(summary.get(field), dict) else {}
    return {category: int(values.get(category, 0)) for category in CATEGORY_NAMES}


def render_claim(claim: dict[str, Any], dispatch_path: Path) -> str:
    lines = [
        f"# {claim['claim_id']}",
        "",
        f"Package: `{claim['package_id']}`",
        f"Status: `{claim['claim_status']}`",
        f"Evidence status: `{claim.get('evidence_status', 'unknown')}`",
        f"Evidence usable for goal: `{claim.get('evidence_usable_for_goal', False)}`",
        f"Wave: `{claim['wave']}`",
        f"Owner role: `{claim['owner_role']}`",
        f"Parallel group: `{claim['parallel_group']}`",
        "",
        "## Claim Boundary",
        "",
        claim["claim_boundary"],
        "",
        "## Source Dispatch",
        "",
        f"`{display_path(dispatch_path)}`",
        "",
        "## Next Action",
        "",
        claim["next_action"],
        "",
        "## Dependencies",
        "",
    ]
    dependencies = claim.get("dependencies") or []
    lines.extend(f"- `{dependency}`" for dependency in dependencies) if dependencies else lines.append("- `none`")
    lines.extend(["", "## Required Env", ""])
    required_env = claim.get("required_env") or []
    lines.extend(f"- `{name}`" for name in required_env) if required_env else lines.append("- `none`")
    lines.extend(["", "## Required Artifacts", ""])
    required_artifacts = claim.get("required_artifacts") or []
    lines.extend(f"- `{artifact}`" for artifact in required_artifacts) if required_artifacts else lines.append("- `none`")
    lines.extend(["", "## Expected Artifacts", ""])
    expected_artifacts = claim.get("expected_artifacts") or []
    lines.extend(f"- `{artifact}`" for artifact in expected_artifacts) if expected_artifacts else lines.append("- `none`")
    lines.extend(["", "## Blockers", ""])
    blockers = claim.get("blockers") or []
    lines.extend(f"- `{blocker}`" for blocker in blockers) if blockers else lines.append("- `none`")
    lines.extend(["", "## Resolution Contract", ""])
    resolution_contract = claim.get("resolution_contract") or []
    lines.extend(f"- {item}" for item in resolution_contract) if resolution_contract else lines.append("- `none`")
    lines.extend(["", "## Validation Command", ""])
    if claim.get("validation_command"):
        lines.extend(["```powershell", claim["validation_command"], "```"])
    else:
        lines.append("No validation-only command is currently exposed for this claim.")
    lines.extend(["", "## Execute Command", ""])
    if claim.get("execute_command"):
        lines.append(f"Guard env: `{claim['execute_guard_env']}`")
        lines.extend(["", "```powershell", claim["execute_command"], "```"])
    else:
        lines.append("No execute command is currently exposed for this claim.")
    lines.extend(["", "## Safe Commands", ""])
    safe_commands = claim.get("safe_commands") or []
    fingerprints = claim.get("safe_command_fingerprints") or []
    for index, command in enumerate(safe_commands):
        lines.extend(["```powershell", command, "```", ""])
        if index < len(fingerprints):
            lines.append(f"SHA-256: `{fingerprints[index]['command_sha256']}`")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_bundle(*, report_id: str, dispatch_path: Path, output_dir: Path) -> dict[str, Any]:
    validation_mode = validate_contract(dispatch_path, ML_PARALLEL_WORK_PACKAGES_SCHEMA, validate_ml_parallel_work_packages)
    dispatch = load_json(dispatch_path)
    dispatch_summary = dispatch["summary"]
    dispatch_source_summary = dispatch["source"]["source_status_summary"]
    goal_snapshot = {field: dispatch_source_summary[field] for field in GOAL_STATUS_FIELDS if field in dispatch_source_summary}
    blocked_by_category = read_category_counts(dispatch_summary, "blocked_by_category")
    validation_batch = next(
        batch for batch in dispatch["recommended_batches"] if batch["batch_id"] == "ml-validation-only-ready"
    )
    blocked_batch = next(batch for batch in dispatch["recommended_batches"] if batch["batch_id"] == "ml-blocked-followups")
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames = {claim_filename(claim["claim_id"]) for claim in dispatch["claims"]}
    remove_stale_handoffs(output_dir, expected_filenames)

    claim_files: list[dict[str, Any]] = []
    for claim in dispatch["claims"]:
        path = output_dir / claim_filename(claim["claim_id"])
        path.write_text(render_claim(claim, dispatch_path), encoding="utf-8")
        claim_files.append(
            {
                "claim_id": claim["claim_id"],
                "package_id": claim["package_id"],
                "claim_status": claim["claim_status"],
                "evidence_status": claim["evidence_status"],
                "evidence_usable_for_goal": claim["evidence_usable_for_goal"],
                "block_category": blocked_category(str(claim["claim_status"])),
                "path": display_path(path),
                "validation_command_present": bool(claim.get("validation_command")),
                "execute_guard_env": claim.get("execute_guard_env"),
                "safe_command_fingerprints": claim.get("safe_command_fingerprints", []),
            }
        )

    readme = output_dir / "README.md"
    readme.write_text(render_readme(report_id, dispatch_path, claim_files), encoding="utf-8")

    return {
        "api_version": "tamandua.io/ml-parallel-handoff-bundle/v1",
        "kind": "MLParallelHandoffBundle",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-parallel-handoff-bundle",
            "claim_boundary": (
                "No-execution ML parallel handoff bundle only. Markdown files are coordination aids and "
                "do not execute launchers, acquire samples, train models, run inference, or contact services."
            ),
        },
        "source": {
            "parallel_work_packages": str(dispatch_path),
            "parallel_work_packages_validation": validation_mode,
            "source_work_packages_summary": {
                "claims": len(dispatch["claims"]),
                "claim_ids": sorted(str(claim["claim_id"]) for claim in dispatch["claims"]),
                "parallel_work_packages_validated": validation_mode == "jsonschema+built-in",
                "source_claim_count": dispatch_source_summary["claim_count"],
                "ready_validation_only": dispatch_summary["ready_validation_only"],
                "blocked": dispatch_summary["blocked"],
                "blocked_by_category": blocked_by_category,
                "evidence_exists": dispatch_source_summary["evidence_exists"],
                "evidence_usable_for_goal": dispatch_source_summary["evidence_usable_for_goal"],
                "validation_only_batch_claims": len(validation_batch["claim_ids"]),
                "blocked_followup_batch_claims": len(blocked_batch["claim_ids"]),
                "claims_with_validation_command": dispatch_source_summary["claims_with_validation_command"],
                "claims_with_execute_guard": dispatch_source_summary["claims_with_execute_guard"],
                "by_status": dispatch_source_summary["by_status"],
                **goal_snapshot,
            },
        },
        "output_dir": display_path(output_dir),
        "readme": display_path(readme),
        "claim_files": claim_files,
        "summary": {
            "total_claim_files": len(claim_files),
            "ready_validation_only": sum(1 for item in claim_files if item["claim_status"] == "ready_validation_only"),
            "blocked": sum(1 for item in claim_files if str(item["claim_status"]).startswith("blocked_")),
            "blocked_by_category": blocked_by_category,
            "evidence_exists": sum(1 for item in claim_files if item["claim_status"] == "evidence_exists"),
            "evidence_usable_for_goal": sum(1 for item in claim_files if item["evidence_usable_for_goal"] is True),
            "goal_complete": bool(goal_snapshot.get("goal_complete", False)),
            "completion_state": str(goal_snapshot.get("completion_state", "unknown")),
            "goal_snapshot_anchor_check_passed": bool(goal_snapshot.get("goal_snapshot_anchor_check_passed", False)),
            "goal_usable_required_evidence": int(goal_snapshot.get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int(goal_snapshot.get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str(goal_snapshot.get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(goal_snapshot.get("next_unproven_execute_guard_env", "unknown")),
        },
    }


def render_readme(report_id: str, dispatch_path: Path, claim_files: list[dict[str, Any]]) -> str:
    lines = [
        "# ML Parallel Handoff Bundle",
        "",
        f"Report: `{report_id}`",
        f"Source dispatch: `{display_path(dispatch_path)}`",
        "",
        "This directory is a no-execution coordination bundle. Use validation-only commands first and keep execute commands behind their listed guard env vars.",
        "",
        "## Claim Files",
        "",
    ]
    for item in claim_files:
        lines.append(
            f"- `{item['claim_id']}`: `{item['claim_status']}` "
            f"evidence_status=`{item['evidence_status']}` usable_for_goal=`{item['evidence_usable_for_goal']}` -> `{item['path']}`"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, default=DEFAULT_DISPATCH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-id", default="20260604T_ml_parallel_handoff_bundle")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = build_bundle(report_id=args.report_id, dispatch_path=args.dispatch, output_dir=args.output_dir)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ml_parallel_handoff_bundle=claims:{manifest['summary']['total_claim_files']} json={args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
