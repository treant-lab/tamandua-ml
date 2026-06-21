#!/usr/bin/env python3
"""
Emit a no-execution unblock queue for blocked ML work packages.

The queue normalizes missing env, artifact, and dependency blockers from the
parallel work package dispatch. It does not run launchers or commands.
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
    ContractError,
    validate_contract,
    validate_ml_platform_readiness_audit,
    validate_ml_parallel_work_packages,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_DISPATCH = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json"
DEFAULT_PLATFORM_AUDIT = DEFAULT_RUNS / "20260604T-ml-platform-readiness-audit.json"
WAVE1_REAL_ACQUISITION_GUARD_ENV = "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
VX_ARCHIVE_DOWNLOAD_GUARD_ENV = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
VX_METADATA_ONLY_OPERATOR_NOTE = (
    f" Keep {VX_ARCHIVE_DOWNLOAD_GUARD_ENV} unset; VX/InTheWild remains metadata-only "
    "holdout_candidate context and must not enter train/validation/test splits."
)


CATEGORY_PRIORITY = {
    "dependency": 10,
    "artifact": 20,
    "env": 30,
    "other": 90,
}

PACKAGE_TO_AUDIT_LANE = {
    "ml1_train_candidate_and_model_card": "ml1_candidate",
    "ml2_ml3_onnx_agent_parity": "ml2_ml3_parity",
    "ml4_live_service_benchmark": "ml4_service_benchmark",
    "ml5_full_pipeline_replay": "ml5_pipeline_replay",
    "ml6_cross_time_holdout": "ml6_cross_time_holdout",
}

DEPENDENCY_TO_READINESS_BLOCKER = {
    ("ml2_ml3_onnx_agent_parity", "ml1_train_candidate_and_model_card"): "wave2_ml1_readiness_blocked",
    ("ml4_live_service_benchmark", "ml1_train_candidate_and_model_card"): "wave2_ml1_readiness_blocked",
    ("ml5_full_pipeline_replay", "ml2_ml3_onnx_agent_parity"): "wave2_ml2_ml3_readiness_blocked",
    ("ml5_full_pipeline_replay", "ml4_live_service_benchmark"): "wave2_ml4_readiness_blocked",
    ("ml6_cross_time_holdout", "ml1_train_candidate_and_model_card"): "wave2_ml1_readiness_blocked",
}

RESOLUTION_COMMANDS = {
    "ml_data_governed_acquisition": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    },
    "ml1_train_candidate_and_model_card": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
    },
    "ml2_ml3_onnx_agent_parity": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml2_ml3_parity_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml2_ml3_parity_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_PARITY",
    },
    "ml4_live_service_benchmark": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml4_service_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml4_service_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
    },
    "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    },
    "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
    },
    "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
    },
    "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.json": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\build_ml_replay_holdout_outcomes.py "
            "--kind ml5 --input docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml5-replay-results.json "
            "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml5-replay-outcomes.json "
            "--dataset-id ml-prod-candidate-v1 "
            "--model-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json "
            "--ml-service-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml4-api.json "
            "--agent-parity-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity.json"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\build_ml_replay_holdout_outcomes.py "
            "--kind ml6 --input docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml6-holdout-results.json "
            "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json "
            "--dataset-id ml-prod-candidate-v1 "
            "--training-cutoff $env:TAMANDUA_ML_TRAINING_CUTOFF "
            "--model-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "TAMANDUA_ML_API_KEY": {
        "validation_command": (
            "powershell -NoProfile -Command "
            "\"$value=[Environment]::GetEnvironmentVariable('TAMANDUA_ML_API_KEY','Process'); "
            "if ([string]::IsNullOrWhiteSpace($value) -or $value -eq '<ml-service-api-key>' -or $value.StartsWith('<')) "
            "{ throw 'TAMANDUA_ML_API_KEY missing or placeholder' }; "
            "Write-Host 'TAMANDUA_ML_API_KEY present (value redacted)'\""
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "TAMANDUA_ML_TRAINING_CUTOFF": {
        "validation_command": (
            "powershell -NoProfile -Command "
            "\"$value=[Environment]::GetEnvironmentVariable('TAMANDUA_ML_TRAINING_CUTOFF','Process'); "
            "if ([string]::IsNullOrWhiteSpace($value) -or $value -eq '<candidate-training-cutoff-iso8601>' -or $value.StartsWith('<')) "
            "{ throw 'TAMANDUA_ML_TRAINING_CUTOFF missing or placeholder' }; "
            "try { [DateTimeOffset]::Parse($value) | Out-Null } catch { throw 'TAMANDUA_ML_TRAINING_CUTOFF must be ISO-8601' }; "
            "Write-Host 'TAMANDUA_ML_TRAINING_CUTOFF present and parseable'\""
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def parse_blocker(blocker: str) -> dict[str, str]:
    if blocker.startswith("missing_env:"):
        return {"category": "env", "target": blocker.split(":", 1)[1], "status": "missing_env"}
    if blocker.startswith("missing_required_artifact:"):
        return {"category": "artifact", "target": blocker.split(":", 1)[1], "status": "missing_artifact"}
    if blocker.startswith("dependency_not_evidence:"):
        parts = blocker.split(":")
        dependency = parts[1] if len(parts) > 1 else "unknown"
        dependency_status = parts[2] if len(parts) > 2 else "unknown"
        return {"category": "dependency", "target": dependency, "status": dependency_status}
    return {"category": "other", "target": blocker, "status": "unknown"}


def description_for(item: dict[str, Any]) -> str:
    if item["category"] == "env":
        return f"Set non-placeholder `{item['target']}` before launching `{item['package_id']}`."
    if item["category"] == "artifact":
        return f"Produce required artifact `{item['target']}` before launching `{item['package_id']}`."
    if item["category"] == "dependency":
        return f"Complete dependency `{item['target']}` evidence before launching `{item['package_id']}`."
    return f"Resolve blocker `{item['blocker']}` before launching `{item['package_id']}`."


def resolution_plan_for(item: dict[str, Any], claims_by_package: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if item["category"] == "dependency":
        dependency = claims_by_package.get(str(item["target"]), {})
        command_set = RESOLUTION_COMMANDS.get(str(item["target"]), {})
        validation_command = dependency.get("validation_command") or command_set.get("validation_command")
        execute_command = dependency.get("execute_command") or command_set.get("execute_command")
        execute_guard_env = dependency.get("execute_guard_env") or command_set.get("execute_guard_env")
        command_available = bool(validation_command)
        operator_note = (
            "Run the dependency package validation-only command first; use the guarded execute command only "
            "in the isolated lab after the required guard is set."
            if command_available
            else "Dependency package is not ready for command exposure yet; wait for its own unblock evidence."
        )
        if execute_guard_env == WAVE1_REAL_ACQUISITION_GUARD_ENV:
            operator_note += VX_METADATA_ONLY_OPERATOR_NOTE
        return {
            "kind": "dependency_package",
            "command_source_package_id": str(item["target"]),
            "command_available": command_available,
            "validation_command": str(validation_command) if validation_command else None,
            "execute_command": str(execute_command) if execute_command else None,
            "execute_guard_env": str(execute_guard_env) if execute_guard_env else None,
            "operator_note": operator_note,
        }
    if item["category"] == "artifact":
        command_set = RESOLUTION_COMMANDS.get(str(item["target"]), {})
        validation_command = command_set.get("validation_command")
        execute_command = command_set.get("execute_command")
        execute_guard_env = command_set.get("execute_guard_env")
        command_available = bool(validation_command)
        operator_note = (
            f"Run the attached resolution command to produce or validate `{item['target']}` before relaunching "
            "the dependent package."
            if command_available
            else f"Produce and validate required artifact `{item['target']}` before relaunching the dependent package."
        )
        if execute_guard_env == WAVE1_REAL_ACQUISITION_GUARD_ENV:
            operator_note += VX_METADATA_ONLY_OPERATOR_NOTE
        return {
            "kind": "artifact",
            "command_source_package_id": str(item["package_id"]),
            "command_available": command_available,
            "validation_command": str(validation_command) if validation_command else None,
            "execute_command": str(execute_command) if execute_command else None,
            "execute_guard_env": str(execute_guard_env) if execute_guard_env else None,
            "operator_note": operator_note,
        }
    if item["category"] == "env":
        command_set = RESOLUTION_COMMANDS.get(str(item["target"]), {})
        validation_command = command_set.get("validation_command")
        return {
            "kind": "env",
            "command_source_package_id": str(item["package_id"]),
            "command_available": bool(validation_command),
            "validation_command": str(validation_command) if validation_command else None,
            "execute_command": None,
            "execute_guard_env": None,
            "operator_note": (
                f"Validate non-placeholder `{item['target']}` without printing the secret value."
                if validation_command
                else f"Set non-placeholder environment variable `{item['target']}` in the isolated operator environment."
            ),
        }
    return {
        "kind": "other",
        "command_source_package_id": str(item["package_id"]),
        "command_available": False,
        "validation_command": None,
        "execute_command": None,
        "execute_guard_env": None,
        "operator_note": f"Resolve blocker `{item['blocker']}` and refresh ML status evidence.",
    }


def readiness_blockers_for(item: dict[str, Any], platform_audit: dict[str, Any] | None) -> list[str]:
    if platform_audit is None:
        return []
    lane = PACKAGE_TO_AUDIT_LANE.get(str(item["package_id"]))
    if not lane:
        return []
    audit_blockers = [str(blocker) for blocker in platform_audit.get("blockers", [])]
    lane_prefix = f"{lane}:"

    if item["category"] == "dependency":
        blocker_suffix = DEPENDENCY_TO_READINESS_BLOCKER.get((str(item["package_id"]), str(item["target"])))
        if blocker_suffix:
            blocker = f"{lane_prefix}{blocker_suffix}"
            return [blocker] if blocker in audit_blockers else []
        if item["package_id"] == "ml1_train_candidate_and_model_card":
            return [blocker for blocker in audit_blockers if blocker.startswith(lane_prefix)]

    if item["category"] == "env":
        env_blocker = f"{lane_prefix}missing_env:{item['target']}"
        return [env_blocker] if env_blocker in audit_blockers else []

    if item["category"] == "artifact":
        basename = Path(str(item["target"])).name
        return [
            blocker
            for blocker in audit_blockers
            if blocker.startswith(lane_prefix) and (basename in blocker or str(item["target"]) in blocker)
        ]

    return []


def load_platform_audit(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None:
        return None, None
    validation_mode = validate_contract(path, ML_PLATFORM_READINESS_AUDIT_SCHEMA, validate_ml_platform_readiness_audit)
    return load_json(path), validation_mode


def build_report(*, report_id: str, dispatch_path: Path, platform_audit_path: Path | None = DEFAULT_PLATFORM_AUDIT) -> dict[str, Any]:
    validation_mode = validate_contract(dispatch_path, ML_PARALLEL_WORK_PACKAGES_SCHEMA, validate_ml_parallel_work_packages)
    dispatch = load_json(dispatch_path)
    dispatch_summary = dispatch.get("summary", {}) if isinstance(dispatch.get("summary"), dict) else {}
    dispatch_source_summary = (
        dispatch.get("source", {}).get("source_status_summary", {})
        if isinstance(dispatch.get("source"), dict)
        and isinstance(dispatch.get("source", {}).get("source_status_summary"), dict)
        else {}
    )
    upstream_ready_validation_only = int(dispatch_summary.get("ready_validation_only", 0))
    upstream_blocked = int(dispatch_summary.get("blocked", 0))
    platform_audit, platform_audit_validation = load_platform_audit(platform_audit_path)
    claims_by_package = {str(claim.get("package_id")): claim for claim in dispatch["claims"]}
    items: list[dict[str, Any]] = []
    for claim in dispatch["claims"]:
        for blocker in claim.get("blockers", []):
            parsed = parse_blocker(blocker)
            item = {
                "unblock_id": f"ml-unblock-{len(items) + 1:03d}",
                "claim_id": claim["claim_id"],
                "package_id": claim["package_id"],
                "wave": claim["wave"],
                "owner_role": claim["owner_role"],
                "parallel_group": claim["parallel_group"],
                "source_claim_status": claim["claim_status"],
                "source_evidence_state": claim["evidence_state"],
                "source_validation_command_present": bool(claim.get("validation_command")),
                "source_execute_guard_present": bool(claim.get("execute_guard_env")),
                "category": parsed["category"],
                "target": parsed["target"],
                "blocker_status": parsed["status"],
                "blocker": blocker,
                "description": "",
                "resolution_state": "pending",
            }
            item["description"] = description_for(item)
            item["readiness_blockers"] = readiness_blockers_for(item, platform_audit)
            item["resolution_plan"] = resolution_plan_for(item, claims_by_package)
            items.append(item)

    items.sort(key=lambda item: (CATEGORY_PRIORITY[item["category"]], item["wave"], item["package_id"], item["target"]))
    for index, item in enumerate(items, start=1):
        item["unblock_id"] = f"ml-unblock-{index:03d}"
        item["priority"] = index

    source = {
        "parallel_work_packages": str(dispatch_path),
        "parallel_work_packages_validation": validation_mode,
    }
    if platform_audit_path is not None:
        source["platform_readiness_audit"] = str(platform_audit_path)
        source["platform_readiness_audit_validation"] = str(platform_audit_validation)
    source["source_status_summary"] = {
        "parallel_work_packages_validated": validation_mode == "jsonschema+built-in",
        "platform_readiness_audit_validated": platform_audit_validation == "jsonschema+built-in",
        "dispatch_claims": len(dispatch["claims"]),
        "dispatch_blocked_claims": sum(
            1 for claim in dispatch["claims"] if str(claim.get("claim_status", "")).startswith("blocked_")
        ),
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "dispatch_blockers": sum(len(claim.get("blockers", [])) for claim in dispatch["claims"]),
        "queue_items": len(items),
        "dependency": sum(1 for item in items if item["category"] == "dependency"),
        "artifact": sum(1 for item in items if item["category"] == "artifact"),
        "env": sum(1 for item in items if item["category"] == "env"),
        "other": sum(1 for item in items if item["category"] == "other"),
        "readiness_blocker_links": sum(len(item.get("readiness_blockers", [])) for item in items),
        "items_from_blocked_claims": sum(1 for item in items if str(item["source_claim_status"]).startswith("blocked_")),
        "items_without_command_exposure": sum(
            1
            for item in items
            if item["source_validation_command_present"] is False and item["source_execute_guard_present"] is False
        ),
        "items_with_resolution_command_exposure": sum(
            1 for item in items if item["resolution_plan"]["command_available"] is True
        ),
        "items_without_resolution_command_exposure": sum(
            1 for item in items if item["resolution_plan"]["command_available"] is not True
        ),
        "goal_complete": bool(dispatch_source_summary["goal_complete"]),
        "completion_state": str(dispatch_source_summary["completion_state"]),
        "goal_snapshot_anchor_check_passed": bool(dispatch_source_summary["goal_snapshot_anchor_check_passed"]),
        "goal_missing_requirements": int(dispatch_source_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(dispatch_source_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(dispatch_source_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(dispatch_source_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(dispatch_source_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(dispatch_source_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(dispatch_source_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(dispatch_source_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(dispatch_source_summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": dispatch_source_summary["missing_requirement_ids"],
        "evidence_status_summary": dispatch_source_summary["evidence_status_summary"],
        "next_unproven_requirement": dispatch_source_summary["next_unproven_requirement"],
        "pending_items": sum(1 for item in items if item["resolution_state"] == "pending"),
        "resolved_items": sum(1 for item in items if item["resolution_state"] == "resolved"),
        "pending_item_ids": [item["unblock_id"] for item in items if item["resolution_state"] == "pending"],
        "priority_sequence_valid": [item["priority"] for item in items] == list(range(1, len(items) + 1)),
    }

    return {
        "api_version": "tamandua.io/ml-unblock-queue/v1",
        "kind": "MLUnblockQueue",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-unblock-queue",
            "claim_boundary": (
                "No-execution ML unblock queue only. It records missing inputs from dispatch blockers "
                "and does not run launchers, commands, acquisition, training, inference, or benchmarks."
            ),
        },
        "source": source,
        "summary": {
            "total_items": len(items),
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "dependency": sum(1 for item in items if item["category"] == "dependency"),
            "artifact": sum(1 for item in items if item["category"] == "artifact"),
            "env": sum(1 for item in items if item["category"] == "env"),
            "other": sum(1 for item in items if item["category"] == "other"),
            "readiness_blocker_links": sum(len(item.get("readiness_blockers", [])) for item in items),
            "items_from_blocked_claims": sum(1 for item in items if str(item["source_claim_status"]).startswith("blocked_")),
            "items_without_command_exposure": sum(
                1
                for item in items
                if item["source_validation_command_present"] is False and item["source_execute_guard_present"] is False
            ),
            "items_with_resolution_command_exposure": sum(
                1 for item in items if item["resolution_plan"]["command_available"] is True
            ),
            "items_without_resolution_command_exposure": sum(
                1 for item in items if item["resolution_plan"]["command_available"] is not True
            ),
            "goal_complete": bool(dispatch_source_summary["goal_complete"]),
            "completion_state": str(dispatch_source_summary["completion_state"]),
            "goal_snapshot_anchor_check_passed": bool(dispatch_source_summary["goal_snapshot_anchor_check_passed"]),
            "goal_usable_required_evidence": int(dispatch_source_summary["goal_usable_required_evidence"]),
            "goal_required_evidence_total": int(dispatch_source_summary["goal_required_evidence_total"]),
            "next_unproven_requirement_id": str(dispatch_source_summary["next_unproven_requirement_id"]),
            "next_unproven_execute_guard_env": str(dispatch_source_summary["next_unproven_execute_guard_env"]),
        },
        "items": items,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Unblock Queue",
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
            f"claim=`{item['claim_id']}` target=`{item['target']}`"
        )
        plan = item.get("resolution_plan", {})
        if plan:
            lines.append(
                f"  - Resolution plan: kind=`{plan.get('kind')}` "
                f"command_available=`{plan.get('command_available')}` "
                f"source=`{plan.get('command_source_package_id')}` guard=`{plan.get('execute_guard_env')}`"
            )
            if plan.get("validation_command"):
                lines.append(f"  - Validation command: `{plan.get('validation_command')}`")
        if item.get("readiness_blockers"):
            lines.append(f"  - Readiness blockers: `{', '.join(item['readiness_blockers'])}`")
        lines.append(f"  - {item['description']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, default=DEFAULT_DISPATCH)
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_PLATFORM_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-queue.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-unblock-queue.md")
    parser.add_argument("--report-id", default="20260604T_ml_unblock_queue")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            dispatch_path=args.dispatch,
            platform_audit_path=args.platform_readiness_audit,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_unblock_queue=items:{report['summary']['total_items']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
