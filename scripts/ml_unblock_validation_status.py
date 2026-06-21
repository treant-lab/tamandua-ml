#!/usr/bin/env python3
"""
Evaluate current resolution state for each ML unblock handoff item.

This script is no-execution. It does not run handoff validation commands,
launchers, acquisition, training, inference, publication, benchmarks, or live
services. It inspects current dispatch status, artifact paths, env presence,
and platform readiness audit blockers.
"""

from __future__ import annotations

import argparse
import json
import os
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
    ML_UNBLOCK_HANDOFF_BUNDLE_SCHEMA,
    ML_UNBLOCK_QUEUE_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_platform_readiness_audit,
    validate_ml_parallel_work_packages,
    validate_ml_unblock_handoff_bundle,
    validate_ml_unblock_queue,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_DISPATCH = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260604T-ml-unblock-queue.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260604T-ml-unblock-handoff-bundle.json"
DEFAULT_PLATFORM_AUDIT = DEFAULT_RUNS / "20260604T-ml-platform-readiness-audit.json"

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


PLACEHOLDERS = {
    "TAMANDUA_ML_API_KEY": "<ml-service-api-key>",
    "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>",
}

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


def repo_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def env_present(name: str, environ: dict[str, str]) -> bool:
    value = environ.get(name, "")
    return bool(value.strip()) and value != PLACEHOLDERS.get(name) and not value.startswith("<")


def readiness_evidence_paths(readiness_blockers: list[str]) -> list[str]:
    evidence = {
        path
        for blocker in readiness_blockers
        for path in READINESS_EVIDENCE_TARGETS.get(blocker, [])
    }
    return sorted(evidence)


def evaluate_item(
    item: dict[str, Any],
    dispatch_by_package: dict[str, dict[str, Any]],
    environ: dict[str, str],
    active_readiness_blockers: set[str] | None = None,
) -> dict[str, Any]:
    category = item["category"]
    target = item["target"]
    if category == "dependency":
        package = dispatch_by_package.get(target)
        if package is None:
            primary_resolved = False
            detail = f"dependency package not found in dispatch: {target}"
        else:
            status = package.get("claim_status")
            primary_resolved = status == "evidence_exists"
            detail = f"dependency package status={status}"
    elif category == "artifact":
        path = repo_path(target)
        primary_resolved = path.exists()
        detail = f"artifact exists={primary_resolved}: {path}"
    elif category == "env":
        primary_resolved = env_present(target, environ)
        detail = f"env present={primary_resolved}: {target}"
    else:
        primary_resolved = False
        detail = f"manual review required for blocker: {item['blocker']}"

    readiness_blockers = [str(blocker) for blocker in item.get("readiness_blockers", [])]
    active_readiness_blockers = active_readiness_blockers or set()
    readiness_blockers_active = [blocker for blocker in readiness_blockers if blocker in active_readiness_blockers]
    readiness_paths = readiness_evidence_paths(readiness_blockers)
    resolved = primary_resolved and not readiness_blockers_active
    if readiness_blockers_active:
        detail = f"{detail}; active readiness blockers={','.join(readiness_blockers_active)}"

    return {
        "unblock_id": item["unblock_id"],
        "claim_id": item["claim_id"],
        "package_id": item["package_id"],
        "wave": item["wave"],
        "owner_role": item["owner_role"],
        "parallel_group": item["parallel_group"],
        "category": category,
        "target": target,
        "priority": item["priority"],
        "primary_resolved": primary_resolved,
        "readiness_blockers": readiness_blockers,
        "readiness_blockers_active": readiness_blockers_active,
        "readiness_evidence_paths": readiness_paths,
        "resolved": resolved,
        "resolution_state": "resolved" if resolved else "pending",
        "detail": detail,
    }


def build_report(
    *,
    report_id: str,
    dispatch_path: Path,
    queue_path: Path,
    bundle_path: Path,
    platform_audit_path: Path,
    environ: dict[str, str],
) -> dict[str, Any]:
    queue_mode = validate_contract(queue_path, ML_UNBLOCK_QUEUE_SCHEMA, validate_ml_unblock_queue)
    bundle_mode = validate_contract(bundle_path, ML_UNBLOCK_HANDOFF_BUNDLE_SCHEMA, validate_ml_unblock_handoff_bundle)
    platform_audit_mode = validate_contract(
        platform_audit_path,
        ML_PLATFORM_READINESS_AUDIT_SCHEMA,
        validate_ml_platform_readiness_audit,
    )
    dispatch = load_json(dispatch_path)
    if dispatch.get("api_version") != "tamandua.io/ml-parallel-work-packages/v1" or dispatch.get("kind") != "MLParallelWorkPackages":
        raise ValueError(f"{dispatch_path}: expected ML parallel work packages artifact")
    dispatch_mode = "built-in"
    queue = load_json(queue_path)
    bundle = load_json(bundle_path)
    platform_audit = load_json(platform_audit_path)

    dispatch_by_package = {claim["package_id"]: claim for claim in dispatch["claims"]}
    bundle_ids = {item["unblock_id"] for item in bundle["handoff_files"]}
    active_readiness_blockers = {str(blocker) for blocker in platform_audit.get("blockers", [])}
    items = [evaluate_item(item, dispatch_by_package, environ, active_readiness_blockers) for item in queue["items"]]
    missing_handoff_ids = sorted(item["unblock_id"] for item in queue["items"] if item["unblock_id"] not in bundle_ids)
    pending = [item for item in items if not item["resolved"]]
    resolved = [item for item in items if item["resolved"]]
    categories = ["dependency", "artifact", "env", "other"]
    pending_by_category = {category: sum(1 for item in pending if item["category"] == category) for category in categories}
    resolved_by_category = {category: sum(1 for item in resolved if item["category"] == category) for category in categories}
    dispatch_summary = dispatch.get("summary", {}) if isinstance(dispatch.get("summary"), dict) else {}
    queue_summary = queue.get("summary", {}) if isinstance(queue.get("summary"), dict) else {}
    queue_source_summary = queue.get("source", {}).get("source_status_summary", {})
    if not isinstance(queue_source_summary, dict):
        queue_source_summary = {}
    goal_snapshot = {field: queue_source_summary[field] for field in GOAL_STATUS_FIELDS if field in queue_source_summary}
    bundle_summary = bundle.get("summary", {}) if isinstance(bundle.get("summary"), dict) else {}
    upstream_ready_validation_only = int(dispatch_summary.get("ready_validation_only", 0))
    upstream_blocked = int(dispatch_summary.get("blocked", 0))
    queue_items_from_blocked_claims = int(queue_summary.get("items_from_blocked_claims", 0))
    queue_items_without_command_exposure = int(queue_summary.get("items_without_command_exposure", 0))
    queue_items_with_resolution_command_exposure = int(queue_summary.get("items_with_resolution_command_exposure", 0))
    queue_items_without_resolution_command_exposure = int(queue_summary.get("items_without_resolution_command_exposure", 0))
    bundle_items_from_blocked_claims = int(bundle_summary.get("items_from_blocked_claims", 0))
    bundle_items_without_command_exposure = int(bundle_summary.get("items_without_command_exposure", 0))
    bundle_items_with_resolution_command_exposure = int(bundle_summary.get("items_with_resolution_command_exposure", 0))
    bundle_items_without_resolution_command_exposure = int(
        bundle_summary.get("items_without_resolution_command_exposure", 0)
    )
    source_status_summary = {
        "parallel_work_packages_validated": dispatch_mode in {"jsonschema+built-in", "built-in"},
        "unblock_queue_validated": queue_mode == "jsonschema+built-in",
        "unblock_handoff_bundle_validated": bundle_mode == "jsonschema+built-in",
        "platform_readiness_audit_validated": platform_audit_mode == "jsonschema+built-in",
        "dispatch_claims": len(dispatch["claims"]),
        "queue_items": len(queue["items"]),
        "handoff_files": len(bundle["handoff_files"]),
        "status_items": len(items),
        "resolved": len(resolved),
        "pending": len(pending),
        "missing_handoff_ids": len(missing_handoff_ids),
        "pending_item_ids": [item["unblock_id"] for item in pending],
        "resolved_item_ids": [item["unblock_id"] for item in resolved],
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "items_from_blocked_claims": queue_items_from_blocked_claims,
        "items_without_command_exposure": queue_items_without_command_exposure,
        "items_with_resolution_command_exposure": queue_items_with_resolution_command_exposure,
        "items_without_resolution_command_exposure": queue_items_without_resolution_command_exposure,
        "handoff_items_from_blocked_claims": bundle_items_from_blocked_claims,
        "handoff_items_without_command_exposure": bundle_items_without_command_exposure,
        "handoff_items_with_resolution_command_exposure": bundle_items_with_resolution_command_exposure,
        "handoff_items_without_resolution_command_exposure": bundle_items_without_resolution_command_exposure,
        "dependency_pending": sum(1 for item in pending if item["category"] == "dependency"),
        "artifact_pending": sum(1 for item in pending if item["category"] == "artifact"),
        "env_pending": sum(1 for item in pending if item["category"] == "env"),
        "readiness_blocker_links": sum(len(item["readiness_blockers"]) for item in items),
        "readiness_blockers_active": sum(len(item["readiness_blockers_active"]) for item in items),
        "primary_resolved_but_readiness_blocked": sum(
            1 for item in items if item["primary_resolved"] and item["readiness_blockers_active"]
        ),
        "all_queue_items_have_status": len(items) == len(queue["items"]),
        "all_status_items_have_handoffs": not missing_handoff_ids,
        "priority_sequence_valid": [item["priority"] for item in items] == list(range(1, len(items) + 1)),
        **goal_snapshot,
    }

    return {
        "api_version": "tamandua.io/ml-unblock-validation-status/v1",
        "kind": "MLUnblockValidationStatus",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-unblock-validation-status",
            "claim_boundary": (
                "No-execution ML unblock validation status only. It inspects dispatch, artifact paths, "
                "env presence, and platform readiness audit blockers without running handoff commands, "
                "launchers, acquisition, training, inference, publication, benchmarks, or live services."
            ),
        },
        "source": {
            "parallel_work_packages": str(dispatch_path),
            "parallel_work_packages_validation": dispatch_mode,
            "unblock_queue": str(queue_path),
            "unblock_queue_validation": queue_mode,
            "unblock_handoff_bundle": str(bundle_path),
            "unblock_handoff_bundle_validation": bundle_mode,
            "platform_readiness_audit": str(platform_audit_path),
            "platform_readiness_audit_validation": platform_audit_mode,
            "source_status_summary": source_status_summary,
        },
        "summary": {
            "total_items": len(items),
            "resolved": len(resolved),
            "pending": len(pending),
            "missing_handoff_ids": len(missing_handoff_ids),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "items_from_blocked_claims": queue_items_from_blocked_claims,
            "items_without_command_exposure": queue_items_without_command_exposure,
            "items_with_resolution_command_exposure": queue_items_with_resolution_command_exposure,
            "items_without_resolution_command_exposure": queue_items_without_resolution_command_exposure,
            "handoff_items_from_blocked_claims": bundle_items_from_blocked_claims,
            "handoff_items_without_command_exposure": bundle_items_without_command_exposure,
            "handoff_items_with_resolution_command_exposure": bundle_items_with_resolution_command_exposure,
            "handoff_items_without_resolution_command_exposure": bundle_items_without_resolution_command_exposure,
            "dependency_pending": sum(1 for item in pending if item["category"] == "dependency"),
            "artifact_pending": sum(1 for item in pending if item["category"] == "artifact"),
            "env_pending": sum(1 for item in pending if item["category"] == "env"),
            "readiness_blocker_links": sum(len(item["readiness_blockers"]) for item in items),
            "readiness_blockers_active": sum(len(item["readiness_blockers_active"]) for item in items),
            "primary_resolved_but_readiness_blocked": sum(
                1 for item in items if item["primary_resolved"] and item["readiness_blockers_active"]
            ),
            "goal_complete": bool(goal_snapshot.get("goal_complete", False)),
            "completion_state": str(goal_snapshot.get("completion_state", "unknown")),
            "goal_usable_required_evidence": int(goal_snapshot.get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int(goal_snapshot.get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str(goal_snapshot.get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(goal_snapshot.get("next_unproven_execute_guard_env", "unknown")),
        },
        "missing_handoff_ids": missing_handoff_ids,
        "items": items,
        "next_pending_items": pending[:3],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Unblock Validation Status",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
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
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Items", ""])
    for item in report["items"]:
        lines.append(
            f"- `{item['unblock_id']}` priority=`{item['priority']}` category=`{item['category']}` "
            f"state=`{item['resolution_state']}` target=`{item['target']}`"
        )
        lines.append(f"  - {item['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, default=DEFAULT_DISPATCH)
    parser.add_argument("--unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_PLATFORM_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-validation-status.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-validation-status.md")
    parser.add_argument("--report-id", default="20260604T_ml_unblock_validation_status")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            dispatch_path=args.dispatch,
            queue_path=args.unblock_queue,
            bundle_path=args.bundle,
            platform_audit_path=args.platform_readiness_audit,
            environ=dict(os.environ),
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_unblock_validation_status=pending:{report['summary']['pending']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
