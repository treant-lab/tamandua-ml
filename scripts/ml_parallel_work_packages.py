#!/usr/bin/env python3
"""
Emit no-execution parallel work packages for the Tamandua ML execution plan.

The output is a dispatch/coordination artifact. It does not acquire samples,
train models, run inference, execute launchers, or contact live services.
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
    EXECUTION_PLAN_SCHEMA,
    EXECUTION_STATUS_SCHEMA,
    ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
    ContractError,
    validate_contract,
    validate_execution_plan,
    validate_ml_execution_master_handoff,
    validate_execution_status,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PLAN = DEFAULT_RUNS / "20260604T-ml-execution-plan.json"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_MASTER_HANDOFF = DEFAULT_RUNS / "20260621T-ml-execution-master-handoff-post-readiness-refresh.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")


RESOLUTION_CONTRACTS: dict[str, list[str]] = {
    "ml0_contracts_and_smoke_refresh": [
        "Smoke artifacts are coordination evidence only and must not be treated as production model proof.",
        "Regenerate contracts, smoke reports, model card, and consistency checks when any ML schema changes.",
    ],
    "ml_data_governed_acquisition": [
        "Use an external TAMANDUA_ML_DATA_ROOT outside the repository and keep raw malware out of Git.",
        "Publish docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json only after canonical dataset_id=ml-prod-candidate-v1, purpose=training, split coverage, and no unresolved labels.",
        "Include MalwareBazaar/goodware production samples; keep VX/InTheWild inventory metadata-only unless a separate holdout approval changes its role.",
    ],
    "ml_vx_inventory_holdout": [
        "Maintain docs/benchmarks/runs/ml-vx-inthewild-inventory.json as metadata-only VX/InTheWild holdout_candidate evidence.",
        "The inventory must not include extracted raw binaries, must not mark used_in_training=true, and must remain reserved for ML-6 holdout approval.",
        "Keep TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset for this package; VX samples must not enter train/validation/test splits.",
    ],
    "ml1_train_candidate_and_model_card": [
        "Require canonical docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json before training.",
        "Produce ML-1 report, model card, encoder artifacts, and canonical docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx.",
        "The candidate ONNX must be non-empty, have a recorded lowercase SHA-256, and come from the production candidate artifacts path.",
    ],
    "ml2_ml3_onnx_agent_parity": [
        "Require ML-1 evidence and canonical non-empty malware_smell.onnx with lowercase SHA-256 before parity.",
        "Produce ML-3 parity evidence comparing server PyTorch/ONNX and Rust agent inference on the same fixture.",
        "Do not claim agent readiness until fixture contract and parity report both validate.",
    ],
    "ml4_live_service_benchmark": [
        "Require ML-1 evidence plus TAMANDUA_ML_API_KEY set out-of-band; do not inline the API key in artifacts or commands.",
        "Base URL must be an http/https origin without embedded credentials and must not be a placeholder.",
        "Benchmark GET /health, GET /ready, POST /predict, and POST /predict/batch with quality gates recorded in the ML-4 report.",
    ],
    "ml5_full_pipeline_replay": [
        "Require ML-3 agent parity and ML-4 service benchmark evidence before replay.",
        "Replay outcomes must be metadata-only and contain malicious plus benign samples.",
        "Each replay sample must carry deterministic_detected and ml_detected verdicts before ML-5 can unblock downstream work.",
    ],
    "ml6_cross_time_holdout": [
        "Require ML-1 evidence, ISO-8601 TAMANDUA_ML_TRAINING_CUTOFF, and non-overlap with training data.",
        "Use post-cutoff MalwareBazaar/VirusShare/goodware holdouts plus VX/InTheWild metadata-only holdout_candidate inventory.",
        "Holdout prediction outcomes must remain metadata-only and must not include raw sample payloads.",
    ],
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def validate_ref(path: Path, schema: Path, validator: Any) -> tuple[str, dict[str, Any]]:
    mode = validate_contract(path, schema, validator)
    return mode, load_json(path)


def action_for_package(status: dict[str, Any], package_id: str) -> dict[str, Any] | None:
    for action in status.get("next_actions", []):
        if action.get("package_id") == package_id and action.get("action_type") in {
            "launch_package",
            "publish_dataset_manifest",
        }:
            return action
    return None


def claim_status_from_evidence_state(evidence_state: str) -> str:
    if evidence_state == "blocked_missing_env":
        return "blocked_env"
    if evidence_state == "blocked_missing_artifact":
        return "blocked_artifact"
    if evidence_state in {"ready_validation_only", "blocked_dependency", "evidence_exists"}:
        return evidence_state
    return ""


def classify_claim(package: dict[str, Any], status_package: dict[str, Any], action: dict[str, Any] | None) -> str:
    claim_status = claim_status_from_evidence_state(str(status_package.get("evidence_state", "")))
    if claim_status:
        return claim_status
    if action and action.get("validation_command"):
        return "ready_validation_only"
    blockers = status_package.get("blockers", [])
    if any("missing_env:" in blocker for blocker in blockers):
        return "blocked_env"
    if any("missing_required_artifact:" in blocker for blocker in blockers):
        return "blocked_artifact"
    if any("dependency_not_evidence:" in blocker for blocker in blockers):
        return "blocked_dependency"
    if package.get("status") == "evidence_exists":
        return "evidence_exists"
    return "blocked_dependency"


def blocked_category(claim_status: str) -> str:
    if claim_status == "blocked_dependency":
        return "dependency"
    if claim_status == "blocked_artifact":
        return "artifact"
    if claim_status == "blocked_env":
        return "env"
    if claim_status.startswith("blocked_"):
        return "other"
    return "other"


def evidence_status_for_claim(package_id: str, claim_status: str) -> str:
    if claim_status == "ready_validation_only":
        return "validation_only_not_evidence"
    if claim_status.startswith("blocked_"):
        return claim_status
    if package_id == "ml0_contracts_and_smoke_refresh":
        return "smoke_artifact"
    if package_id == "ml_vx_inventory_holdout":
        return "metadata_only"
    return "coordination_only"


def evidence_usable_for_goal(package_id: str, claim_status: str) -> bool:
    # Dispatch claims are coordination artifacts. Production goal completion is
    # proven by the master handoff audit, not by local file presence here.
    return False


def resolution_contract_for_package(package_id: str) -> list[str]:
    return RESOLUTION_CONTRACTS.get(
        package_id,
        ["Resolve listed dependencies, required env, and required artifacts before launch eligibility can change."],
    )


def build_report(*, report_id: str, plan_path: Path, status_path: Path, master_handoff_path: Path) -> dict[str, Any]:
    plan_mode, plan = validate_ref(plan_path, EXECUTION_PLAN_SCHEMA, validate_execution_plan)
    status_mode, status = validate_ref(status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status)
    master_mode, master = validate_ref(
        master_handoff_path,
        ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
        validate_ml_execution_master_handoff,
    )
    master_summary = master["summary"]
    master_completion = master["goal_completion_audit"]
    status_by_id = {package["package_id"]: package for package in status["packages"]}

    claims: list[dict[str, Any]] = []
    for package in plan["packages"]:
        package_id = package["package_id"]
        status_package = status_by_id.get(package_id, {})
        action = action_for_package(status, package_id)
        claim_status = classify_claim(package, status_package, action)
        evidence_state = str(status_package.get("evidence_state", claim_status))
        validation_command = action.get("validation_command") if action else None
        execute_command = action.get("execute_command") if action else None
        execute_guard_env = action.get("execute_guard_env") if action else None
        evidence_status = evidence_status_for_claim(package_id, claim_status)
        claims.append(
            {
                "claim_id": f"ml-{package_id}",
                "package_id": package_id,
                "wave": package["wave"],
                "parallel_group": package["parallel_group"],
                "owner_role": package["owner_role"],
                "claim_status": claim_status,
                "evidence_state": evidence_state,
                "evidence_status": evidence_status,
                "evidence_usable_for_goal": evidence_usable_for_goal(package_id, claim_status),
                "dependencies": package["dependencies"],
                "required_env": package["required_env"],
                "required_artifacts": package["required_artifacts"],
                "expected_artifacts": package["expected_artifacts"],
                "validation_command": validation_command,
                "execute_command": execute_command,
                "execute_guard_env": execute_guard_env,
                "safe_commands": package["safe_commands"],
                "safe_command_fingerprints": package["safe_command_fingerprints"],
                "blockers": status_package.get("blockers", []),
                "claim_boundary": package["claim_boundary"],
                "next_action": package["next_action"],
                "resolution_contract": resolution_contract_for_package(package_id),
            }
        )

    ready_validation_only = [claim for claim in claims if claim["claim_status"] == "ready_validation_only"]
    blocked = [claim for claim in claims if claim["claim_status"].startswith("blocked_")]
    evidence_exists = [claim for claim in claims if claim["claim_status"] == "evidence_exists"]
    evidence_usable_for_goal_count = sum(1 for claim in claims if claim["evidence_usable_for_goal"] is True)
    by_status: dict[str, int] = {}
    by_wave: dict[str, dict[str, int]] = {}
    blocked_by_category = {category: 0 for category in CATEGORY_NAMES}
    for claim in claims:
        by_status[claim["claim_status"]] = by_status.get(claim["claim_status"], 0) + 1
        wave_key = str(claim["wave"])
        by_wave.setdefault(wave_key, {})
        by_wave[wave_key][claim["claim_status"]] = by_wave[wave_key].get(claim["claim_status"], 0) + 1
        if str(claim["claim_status"]).startswith("blocked_"):
            blocked_by_category[blocked_category(str(claim["claim_status"]))] += 1
    plan_package_ids = {str(package["package_id"]) for package in plan["packages"]}
    status_package_ids = {str(package["package_id"]) for package in status["packages"]}
    validation_batch_claim_ids = [claim["claim_id"] for claim in ready_validation_only]
    blocked_batch_claim_ids = [claim["claim_id"] for claim in blocked]
    source_status_summary = {
        "execution_plan_validated": plan_mode == "jsonschema+built-in",
        "execution_status_validated": status_mode == "jsonschema+built-in",
        "master_handoff_validated": master_mode == "jsonschema+built-in",
        "plan_packages": len(plan["packages"]),
        "status_packages": len(status["packages"]),
        "status_package_ids_match_plan": plan_package_ids == status_package_ids,
        "next_actions": len(status.get("next_actions", [])),
        "claim_count": len(claims),
        "ready_validation_only": len(ready_validation_only),
        "blocked": len(blocked),
        "evidence_exists": len(evidence_exists),
        "evidence_usable_for_goal": evidence_usable_for_goal_count,
        "blocked_env": by_status.get("blocked_env", 0),
        "blocked_artifact": by_status.get("blocked_artifact", 0),
        "blocked_dependency": by_status.get("blocked_dependency", 0),
        "blocked_by_category": blocked_by_category,
        "claims_with_validation_command": sum(1 for claim in claims if claim.get("validation_command")),
        "claims_with_execute_guard": sum(1 for claim in claims if claim.get("execute_guard_env")),
        "validation_only_batch_claims": len(validation_batch_claim_ids),
        "blocked_followup_batch_claims": len(blocked_batch_claim_ids),
        "goal_complete": bool(master_summary["goal_complete"]),
        "completion_state": str(master_summary["completion_state"]),
        "goal_snapshot_anchor_check_passed": bool(master_summary["wave1_goal_snapshot_anchor_check_passed"]),
        "goal_missing_requirements": int(master_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(master_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(master_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(master_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(master_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(master_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(master_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(master_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(master_summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": master_summary["missing_requirement_ids"],
        "evidence_status_summary": master_completion["evidence_status_summary"],
        "next_unproven_requirement": master_completion["next_unproven_requirement"],
        "by_status": by_status,
        "by_wave": by_wave,
    }

    return {
        "api_version": "tamandua.io/ml-parallel-work-packages/v1",
        "kind": "MLParallelWorkPackages",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-parallel-work-packages",
            "claim_boundary": (
                "No-execution ML parallel work package dispatch only. Does not acquire samples, train models, "
                "run inference, execute launchers, or contact live services."
            ),
        },
        "source": {
            "execution_plan": str(plan_path),
            "execution_plan_validation": plan_mode,
            "execution_status": str(status_path),
            "execution_status_validation": status_mode,
            "master_handoff": str(master_handoff_path),
            "master_handoff_validation": master_mode,
            "source_status_summary": source_status_summary,
        },
        "summary": {
            "total_claims": len(claims),
            "ready_validation_only": len(ready_validation_only),
            "blocked": len(blocked),
            "evidence_usable_for_goal": evidence_usable_for_goal_count,
            "goal_complete": bool(master_summary["goal_complete"]),
            "completion_state": str(master_summary["completion_state"]),
            "goal_snapshot_anchor_check_passed": bool(master_summary["wave1_goal_snapshot_anchor_check_passed"]),
            "goal_usable_required_evidence": int(master_summary["goal_usable_required_evidence"]),
            "goal_required_evidence_total": int(master_summary["goal_required_evidence_total"]),
            "next_unproven_requirement_id": str(master_summary["next_unproven_requirement_id"]),
            "next_unproven_execute_guard_env": str(master_summary["next_unproven_execute_guard_env"]),
            "blocked_by_category": blocked_by_category,
            "by_wave": by_wave,
        },
        "claims": claims,
        "recommended_batches": [
            {
                "batch_id": "ml-validation-only-ready",
                "claim_ids": validation_batch_claim_ids,
                "mode": "validation_only",
                "claim_boundary": "Runs validation-only launcher checks only; does not set execution guard env vars.",
            },
            {
                "batch_id": "ml-blocked-followups",
                "claim_ids": blocked_batch_claim_ids,
                "mode": "dependency_followup",
                "claim_boundary": "Collect missing env/artifact/dependency inputs before execution can be considered.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Parallel Work Packages",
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
    lines.extend(["", "## Claims", ""])
    for claim in report["claims"]:
        lines.append(
            f"- `{claim['claim_id']}`: `{claim['claim_status']}` wave=`{claim['wave']}` group=`{claim['parallel_group']}`"
        )
        lines.append(
            f"  - evidence status: `{claim['evidence_status']}`, usable_for_goal=`{claim['evidence_usable_for_goal']}`"
        )
        if claim.get("validation_command"):
            lines.append(f"  - validation: `{claim['validation_command']}`")
        if claim.get("execute_guard_env"):
            lines.append(f"  - execute guard: `{claim['execute_guard_env']}`")
        if claim.get("blockers"):
            lines.append(f"  - blockers: `{', '.join(claim['blockers'])}`")
        for item in claim.get("resolution_contract", []):
            lines.append(f"  - resolution contract: {item}")
    lines.extend(["", "## Recommended Batches", ""])
    for batch in report["recommended_batches"]:
        lines.append(f"- `{batch['batch_id']}`: mode=`{batch['mode']}` claims=`{', '.join(batch['claim_ids'])}`")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--master-handoff", type=Path, default=DEFAULT_MASTER_HANDOFF)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-parallel-work-packages-post-readiness-refresh.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-parallel-work-packages-post-readiness-refresh.md",
    )
    parser.add_argument("--report-id", default="20260621T_ml_parallel_work_packages_post_readiness_refresh")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            plan_path=args.plan,
            status_path=args.status,
            master_handoff_path=args.master_handoff,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(
        f"ml_parallel_work_packages=ready_validation_only:{report['summary']['ready_validation_only']} "
        f"blocked:{report['summary']['blocked']} json={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
