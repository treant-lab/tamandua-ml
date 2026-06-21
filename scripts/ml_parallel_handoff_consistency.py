#!/usr/bin/env python3
"""
Check consistency between ML parallel dispatch and per-claim handoff bundle.

This is a no-execution consistency probe. It validates existing artifacts and
reads Markdown handoff files, but does not run any launchers or commands.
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
    ML_PARALLEL_HANDOFF_BUNDLE_SCHEMA,
    ML_PARALLEL_WORK_PACKAGES_SCHEMA,
    ContractError,
    resolve_report_path,
    validate_contract,
    validate_ml_parallel_handoff_bundle,
    validate_ml_parallel_work_packages,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_DISPATCH = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260604T-ml-parallel-handoff-bundle.json"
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


def blocked_category(status: str) -> str | None:
    if status == "blocked_dependency":
        return "dependency"
    if status == "blocked_artifact":
        return "artifact"
    if status == "blocked_env":
        return "env"
    if status.startswith("blocked_"):
        return "other"
    return None


def empty_category_counts() -> dict[str, int]:
    return {category: 0 for category in CATEGORY_NAMES}


def category_counts_from_statuses(claims: list[dict[str, Any]]) -> dict[str, int]:
    counts = empty_category_counts()
    for claim in claims:
        category = blocked_category(str(claim.get("claim_status", "")))
        if category is not None:
            counts[category] += 1
    return counts


def normalized_category_counts(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    counts = empty_category_counts()
    for category in CATEGORY_NAMES:
        if category not in value:
            return None
        counts[category] = int(value[category])
    return counts


def read_goal_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not set(GOAL_STATUS_FIELDS).issubset(value):
        return None
    return {field: value[field] for field in GOAL_STATUS_FIELDS}


def actual_handoff_files(bundle: dict[str, Any], manifest_parent: Path) -> set[Path]:
    claim_files = bundle.get("claim_files", []) if isinstance(bundle.get("claim_files"), list) else []
    expected_paths = [
        resolve_report_path(str(item["path"]), manifest_parent)
        for item in claim_files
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


def build_report(*, report_id: str, dispatch_path: Path, bundle_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        dispatch_mode = validate_contract(dispatch_path, ML_PARALLEL_WORK_PACKAGES_SCHEMA, validate_ml_parallel_work_packages)
        dispatch = load_json(dispatch_path)
        add_check(checks, "dispatch_valid", True, f"{dispatch_path} ({dispatch_mode})")
    except (ContractError, OSError, ValueError) as exc:
        dispatch = {"claims": []}
        blockers.append("dispatch_invalid")
        add_check(checks, "dispatch_valid", False, str(exc))

    try:
        bundle_mode = validate_contract(bundle_path, ML_PARALLEL_HANDOFF_BUNDLE_SCHEMA, validate_ml_parallel_handoff_bundle)
        bundle = load_json(bundle_path)
        add_check(checks, "handoff_bundle_valid", True, f"{bundle_path} ({bundle_mode})")
    except (ContractError, OSError, ValueError) as exc:
        bundle = {"claim_files": []}
        blockers.append("handoff_bundle_invalid")
        add_check(checks, "handoff_bundle_valid", False, str(exc))

    dispatch_by_claim = {claim["claim_id"]: claim for claim in dispatch.get("claims", [])}
    bundle_by_claim = {item["claim_id"]: item for item in bundle.get("claim_files", [])}
    bundle_source = bundle.get("source", {}) if isinstance(bundle.get("source"), dict) else {}
    bundle_source_matches_dispatch = refs_match(bundle_source.get("parallel_work_packages", ""), dispatch_path)
    add_check(
        checks,
        "bundle_source_matches_dispatch",
        bundle_source_matches_dispatch,
        str(bundle_source.get("parallel_work_packages", "")),
    )
    if not bundle_source_matches_dispatch:
        blockers.append("parallel_handoff_bundle_dispatch_source_mismatch")

    dispatch_ids = set(dispatch_by_claim)
    bundle_ids = set(bundle_by_claim)
    ids_match = dispatch_ids == bundle_ids
    add_check(checks, "claim_ids_match", ids_match, f"dispatch={len(dispatch_ids)} bundle={len(bundle_ids)}")
    if not ids_match:
        blockers.append("claim_ids_mismatch")

    manifest_parent = bundle_path.parent
    expected_handoff_paths = {
        resolve_report_path(str(item["path"]), manifest_parent).resolve()
        for item in bundle.get("claim_files", [])
        if isinstance(item, dict) and item.get("path")
    }
    orphan_handoff_files = sorted(
        path.name for path in actual_handoff_files(bundle, manifest_parent).difference(expected_handoff_paths)
    )
    add_check(checks, "no_orphan_handoff_files", not orphan_handoff_files, ", ".join(orphan_handoff_files))
    if orphan_handoff_files:
        blockers.append("orphan_parallel_handoff_files")

    status_mismatches: list[str] = []
    evidence_mismatches: list[str] = []
    fingerprint_mismatches: list[str] = []
    category_mismatches: list[str] = []
    content_mismatches: list[str] = []
    for claim_id in sorted(dispatch_ids.intersection(bundle_ids)):
        claim = dispatch_by_claim[claim_id]
        item = bundle_by_claim[claim_id]
        if claim["claim_status"] != item["claim_status"]:
            status_mismatches.append(claim_id)
        if claim.get("evidence_status") != item.get("evidence_status"):
            evidence_mismatches.append(f"{claim_id}:evidence_status")
        if claim.get("evidence_usable_for_goal") != item.get("evidence_usable_for_goal"):
            evidence_mismatches.append(f"{claim_id}:evidence_usable_for_goal")
        if claim.get("execute_guard_env") != item.get("execute_guard_env"):
            status_mismatches.append(f"{claim_id}:execute_guard_env")
        if claim.get("safe_command_fingerprints", []) != item.get("safe_command_fingerprints", []):
            fingerprint_mismatches.append(f"{claim_id}:safe_command_fingerprints")
        expected_category = blocked_category(str(claim["claim_status"]))
        if item.get("block_category") != expected_category:
            category_mismatches.append(f"{claim_id}:{item.get('block_category')}!={expected_category}")
        handoff_path = resolve_report_path(str(item["path"]), manifest_parent)
        content = handoff_path.read_text(encoding="utf-8")
        required_fragments = [
            claim["claim_id"],
            claim["package_id"],
            claim["claim_status"],
            claim["owner_role"],
            claim["parallel_group"],
            claim["claim_boundary"],
        ]
        required_fragments.extend(str(item) for item in claim.get("resolution_contract") or [])
        if claim.get("validation_command"):
            required_fragments.append(claim["validation_command"])
        if claim.get("execute_command"):
            required_fragments.append(claim["execute_command"])
        if claim.get("execute_guard_env"):
            required_fragments.append(claim["execute_guard_env"])
        required_fragments.extend(str(command) for command in claim.get("safe_commands") or [])
        required_fragments.extend(
            str(fingerprint.get("command_sha256", ""))
            for fingerprint in claim.get("safe_command_fingerprints") or []
        )
        missing_fragments = [fragment for fragment in required_fragments if fragment not in content]
        if missing_fragments:
            content_mismatches.append(f"{claim_id}:{','.join(missing_fragments)}")

    add_check(checks, "claim_status_and_guard_match", not status_mismatches, ", ".join(status_mismatches))
    if status_mismatches:
        blockers.append("claim_status_or_guard_mismatch")
    add_check(checks, "claim_evidence_usability_match", not evidence_mismatches, ", ".join(evidence_mismatches))
    if evidence_mismatches:
        blockers.append("claim_evidence_usability_mismatch")
    add_check(checks, "claim_safe_command_fingerprints_match", not fingerprint_mismatches, ", ".join(fingerprint_mismatches))
    if fingerprint_mismatches:
        blockers.append("claim_safe_command_fingerprint_mismatch")
    add_check(checks, "claim_block_category_match", not category_mismatches, ", ".join(category_mismatches))
    if category_mismatches:
        blockers.append("claim_block_category_mismatch")
    add_check(checks, "handoff_content_matches_claims", not content_mismatches, ", ".join(content_mismatches))
    if content_mismatches:
        blockers.append("handoff_content_mismatch")

    dispatch_validation_command_claims = sum(1 for claim in dispatch_by_claim.values() if claim.get("validation_command"))
    dispatch_execute_guard_claims = sum(1 for claim in dispatch_by_claim.values() if claim.get("execute_guard_env"))
    bundle_validation_command_claim_files = sum(
        1 for item in bundle.get("claim_files", []) if item.get("validation_command_present") is True
    )
    bundle_execute_guard_claim_files = sum(1 for item in bundle.get("claim_files", []) if item.get("execute_guard_env"))
    dispatch_evidence_usable_for_goal = sum(
        1 for claim in dispatch_by_claim.values() if claim.get("evidence_usable_for_goal") is True
    )
    bundle_evidence_usable_for_goal = sum(
        1 for item in bundle.get("claim_files", []) if item.get("evidence_usable_for_goal") is True
    )
    command_exposure_match = (
        dispatch_validation_command_claims == bundle_validation_command_claim_files
        and dispatch_execute_guard_claims == bundle_execute_guard_claim_files
    )
    command_exposure_detail = json.dumps(
        {
            "dispatch_validation_command_claims": dispatch_validation_command_claims,
            "bundle_validation_command_claim_files": bundle_validation_command_claim_files,
            "dispatch_execute_guard_claims": dispatch_execute_guard_claims,
            "bundle_execute_guard_claim_files": bundle_execute_guard_claim_files,
        },
        sort_keys=True,
    )
    add_check(checks, "claim_command_exposure_match", command_exposure_match, command_exposure_detail)
    if not command_exposure_match:
        blockers.append("claim_command_exposure_mismatch")

    dispatch_blocked_by_category = category_counts_from_statuses(list(dispatch_by_claim.values()))
    bundle_blocked_by_category = empty_category_counts()
    for item in bundle.get("claim_files", []):
        category = item.get("block_category")
        if category in bundle_blocked_by_category:
            bundle_blocked_by_category[str(category)] += 1
        elif blocked_category(str(item.get("claim_status", ""))) is not None:
            bundle_blocked_by_category["other"] += 1
    dispatch_summary_blocked_by_category = normalized_category_counts(
        ((dispatch.get("summary") or {}).get("blocked_by_category") if isinstance(dispatch.get("summary"), dict) else None)
    )
    dispatch_source_blocked_by_category = normalized_category_counts(
        (
            ((dispatch.get("source") or {}).get("source_status_summary") or {}).get("blocked_by_category")
            if isinstance(dispatch.get("source"), dict)
            and isinstance((dispatch.get("source") or {}).get("source_status_summary"), dict)
            else None
        )
    )
    bundle_summary_blocked_by_category = normalized_category_counts(
        ((bundle.get("summary") or {}).get("blocked_by_category") if isinstance(bundle.get("summary"), dict) else None)
    )
    bundle_source_blocked_by_category = normalized_category_counts(
        (
            ((bundle.get("source") or {}).get("source_work_packages_summary") or {}).get("blocked_by_category")
            if isinstance(bundle.get("source"), dict)
            and isinstance((bundle.get("source") or {}).get("source_work_packages_summary"), dict)
            else None
        )
    )
    category_rollups = [
        dispatch_blocked_by_category,
        bundle_blocked_by_category,
        dispatch_summary_blocked_by_category,
        dispatch_source_blocked_by_category,
        bundle_summary_blocked_by_category,
        bundle_source_blocked_by_category,
    ]
    category_rollups_match = all(rollup == dispatch_blocked_by_category for rollup in category_rollups)
    category_detail = json.dumps(
        {
            "dispatch": dispatch_blocked_by_category,
            "bundle": bundle_blocked_by_category,
            "dispatch_summary": dispatch_summary_blocked_by_category,
            "dispatch_source": dispatch_source_blocked_by_category,
            "bundle_summary": bundle_summary_blocked_by_category,
            "bundle_source": bundle_source_blocked_by_category,
        },
        sort_keys=True,
    )
    add_check(checks, "blocked_category_rollups_match", category_rollups_match, category_detail)
    if not category_rollups_match:
        blockers.append("blocked_category_rollup_mismatch")

    dispatch_source_summary = (
        (dispatch.get("source") or {}).get("source_status_summary", {})
        if isinstance(dispatch.get("source"), dict)
        else {}
    )
    bundle_source_summary = (
        (bundle.get("source") or {}).get("source_work_packages_summary", {})
        if isinstance(bundle.get("source"), dict)
        else {}
    )
    dispatch_goal_snapshot = read_goal_snapshot(dispatch_source_summary)
    bundle_goal_snapshot = read_goal_snapshot(bundle_source_summary)
    goal_snapshot_matches_dispatch = (
        dispatch_goal_snapshot is not None and dispatch_goal_snapshot == bundle_goal_snapshot
    )
    add_check(
        checks,
        "goal_snapshot_matches_dispatch",
        goal_snapshot_matches_dispatch,
        json.dumps({"dispatch": dispatch_goal_snapshot, "bundle": bundle_goal_snapshot}, sort_keys=True),
    )
    if not goal_snapshot_matches_dispatch:
        blockers.append("parallel_goal_snapshot_mismatch")

    consistent = not blockers
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "parallel_work_packages_validation": check_by_name["dispatch_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["dispatch_valid"]["passed"]
        else "invalid",
        "parallel_handoff_bundle_validation": check_by_name["handoff_bundle_valid"]["detail"].split("(", 1)[-1].rstrip(")")
        if check_by_name["handoff_bundle_valid"]["passed"]
        else "invalid",
        "dispatch_valid": check_by_name["dispatch_valid"]["passed"] is True,
        "handoff_bundle_valid": check_by_name["handoff_bundle_valid"]["passed"] is True,
        "bundle_source_matches_dispatch": bundle_source_matches_dispatch,
        "claim_ids_match": ids_match,
        "claim_status_and_guard_match": not status_mismatches,
        "claim_evidence_usability_match": not evidence_mismatches,
        "claim_safe_command_fingerprints_match": not fingerprint_mismatches,
        "claim_block_category_match": not category_mismatches,
        "handoff_content_matches_claims": not content_mismatches,
        "no_orphan_handoff_files": not orphan_handoff_files,
        "claim_command_exposure_match": command_exposure_match,
        "blocked_category_rollups_match": category_rollups_match,
        "goal_snapshot_matches_dispatch": goal_snapshot_matches_dispatch,
        "category_mismatches": len(category_mismatches),
        "fingerprint_mismatches": len(fingerprint_mismatches),
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "blocker_count": len(blockers),
        "dispatch_claims": len(dispatch_ids),
        "handoff_claim_files": len(bundle_ids),
        "source_mismatches": 0 if bundle_source_matches_dispatch else 1,
        "orphan_handoff_files": len(orphan_handoff_files),
        "dispatch_validation_command_claims": dispatch_validation_command_claims,
        "handoff_validation_command_claim_files": bundle_validation_command_claim_files,
        "dispatch_execute_guard_claims": dispatch_execute_guard_claims,
        "handoff_execute_guard_claim_files": bundle_execute_guard_claim_files,
        "dispatch_evidence_usable_for_goal": dispatch_evidence_usable_for_goal,
        "handoff_evidence_usable_for_goal": bundle_evidence_usable_for_goal,
        "ready_validation_only": sum(
            1 for item in bundle.get("claim_files", []) if item["claim_status"] == "ready_validation_only"
        ),
        "blocked": sum(1 for item in bundle.get("claim_files", []) if str(item["claim_status"]).startswith("blocked_")),
        "blocked_by_category": dispatch_blocked_by_category,
        "evidence_exists": sum(1 for item in bundle.get("claim_files", []) if item["claim_status"] == "evidence_exists"),
        "goal_complete": bool((dispatch_goal_snapshot or {}).get("goal_complete", False)),
        "completion_state": str((dispatch_goal_snapshot or {}).get("completion_state", "unknown")),
        "goal_usable_required_evidence": int((dispatch_goal_snapshot or {}).get("goal_usable_required_evidence", 0)),
        "goal_required_evidence_total": int((dispatch_goal_snapshot or {}).get("goal_required_evidence_total", 0)),
        "next_unproven_requirement_id": str((dispatch_goal_snapshot or {}).get("next_unproven_requirement_id", "unknown")),
        "next_unproven_execute_guard_env": str(
            (dispatch_goal_snapshot or {}).get("next_unproven_execute_guard_env", "unknown")
        ),
        "consistent": consistent,
    }
    return {
        "api_version": "tamandua.io/ml-parallel-handoff-consistency/v1",
        "kind": "MLParallelHandoffConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-parallel-handoff-consistency",
            "claim_boundary": (
                "No-execution ML handoff consistency probe only. Does not run launchers, execute commands, "
                "acquire samples, train models, run inference, or contact services."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source_status_summary": source_status_summary,
        "configuration": {
            "parallel_work_packages": str(dispatch_path),
            "parallel_handoff_bundle": str(bundle_path),
        },
        "summary": {
            "dispatch_claims": len(dispatch_ids),
            "handoff_claim_files": len(bundle_ids),
            "source_mismatches": 0 if bundle_source_matches_dispatch else 1,
            "orphan_handoff_files": len(orphan_handoff_files),
            "dispatch_validation_command_claims": dispatch_validation_command_claims,
            "handoff_validation_command_claim_files": bundle_validation_command_claim_files,
            "dispatch_execute_guard_claims": dispatch_execute_guard_claims,
            "handoff_execute_guard_claim_files": bundle_execute_guard_claim_files,
            "dispatch_evidence_usable_for_goal": dispatch_evidence_usable_for_goal,
            "handoff_evidence_usable_for_goal": bundle_evidence_usable_for_goal,
            "ready_validation_only": sum(1 for item in bundle.get("claim_files", []) if item["claim_status"] == "ready_validation_only"),
            "blocked": sum(1 for item in bundle.get("claim_files", []) if str(item["claim_status"]).startswith("blocked_")),
            "blocked_by_category": dispatch_blocked_by_category,
            "evidence_exists": sum(1 for item in bundle.get("claim_files", []) if item["claim_status"] == "evidence_exists"),
            "category_mismatches": len(category_mismatches),
            "fingerprint_mismatches": len(fingerprint_mismatches),
            "goal_complete": bool((dispatch_goal_snapshot or {}).get("goal_complete", False)),
            "completion_state": str((dispatch_goal_snapshot or {}).get("completion_state", "unknown")),
            "goal_usable_required_evidence": int((dispatch_goal_snapshot or {}).get("goal_usable_required_evidence", 0)),
            "goal_required_evidence_total": int((dispatch_goal_snapshot or {}).get("goal_required_evidence_total", 0)),
            "next_unproven_requirement_id": str((dispatch_goal_snapshot or {}).get("next_unproven_requirement_id", "unknown")),
            "next_unproven_execute_guard_env": str(
                (dispatch_goal_snapshot or {}).get("next_unproven_execute_guard_env", "unknown")
            ),
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Parallel Handoff Consistency",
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
    parser.add_argument("--dispatch", type=Path, default=DEFAULT_DISPATCH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-parallel-handoff-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-parallel-handoff-consistency.md")
    parser.add_argument("--report-id", default="20260604T_ml_parallel_handoff_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, dispatch_path=args.dispatch, bundle_path=args.bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_parallel_handoff_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
