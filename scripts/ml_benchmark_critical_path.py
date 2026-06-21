#!/usr/bin/env python3
"""
Derive the critical unblock path for ML benchmark execution.

This no-execution artifact groups pending benchmark blockers by target and
orders them by causal phase: Wave 1 manifest, ML-1 candidate, parity/service,
then platform replay and holdout. It does not run launchers, acquisition,
publication, training, inference, benchmarks, or live services.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_repo_root import resolve_root


ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    ML_BENCHMARK_LANE_ROLLUP_SCHEMA,
    ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_lane_rollup,
    validate_ml_benchmark_unblock_validation_status,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_ROLLUP = DEFAULT_RUNS / "20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json"
DEFAULT_STATUS = DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-post-win-template-gate-threading.json"
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")
NON_GOAL_EVIDENCE_STATUSES = {
    "missing",
    "template_only",
    "blocked_artifact",
    "coordination_only",
    "candidate_required_artifact",
}

PHASES = {
    "manifest_publish_receipt_incomplete": ("01-wave1-manifest-publication", "Complete Wave 1 acquisition receipt and sanitized manifest publication before any candidate benchmark."),
    "missing_canonical_dataset_manifest": ("01-wave1-manifest-publication", "Publish the canonical sanitized dataset manifest consumed by ML-1."),
    "wave1_governed_acquisition": ("01-wave1-manifest-publication", "Complete governed Wave 1 acquisition evidence before candidate benchmark evidence can be accepted."),
    "wave1_sanitized_manifest": ("01-wave1-manifest-publication", "Publish the sanitized manifest evidence before ML-1 consumes the candidate dataset."),
    "wave2_ml1_readiness_blocked": ("02-ml1-candidate-quality", "Clear ML-1 readiness so candidate quality can be measured once, then reused downstream."),
    "missing_ml1_benchmark_report": ("02-ml1-candidate-quality", "Produce the governed ML-1 report; it unblocks parity, service, replay, and holdout lanes."),
    "missing_ml1_model_contract": ("02-ml1-candidate-quality", "Generate the ML-1 model contract from the governed benchmark, dataset manifest, and ONNX artifact."),
    "missing_ml1_model_card": ("02-ml1-candidate-quality", "Generate the ML-1 model card from the governed benchmark, dataset manifest, and candidate model contract."),
    "ml1_model_contract_and_card": ("02-ml1-candidate-quality", "Produce the model contract and model card from ML-1 evidence before candidate promotion."),
    "missing_candidate_onnx_model": ("03-onnx-agent-parity", "Export the candidate ONNX artifact needed by ML-2 and ML-3."),
    "missing_candidate_onnx_metadata": (
        "03-onnx-agent-parity",
        "Export the candidate ONNX metadata sidecar that binds ML-2/ML-3 parity to the generated model contract.",
    ),
    "ml2_pytorch_onnx_parity": ("03-onnx-agent-parity", "Complete PyTorch versus ONNX parity before agent or platform evidence can rely on the exported model."),
    "ml3_agent_onnx_parity": ("03-onnx-agent-parity", "Complete agent-side ONNX parity before platform replay can claim agent-linked ML evidence."),
    "rustc_below_minimum_for_agent_onnx_parity": (
        "03-onnx-agent-parity",
        "Upgrade the agent Rust toolchain to rustc 1.88.0 or newer before ONNX parity can build against ort/libloading.",
    ),
    "wave2_ml2_ml3_readiness_blocked": ("03-onnx-agent-parity", "Clear parity readiness before full platform replay can depend on agent evidence."),
    "missing_ml3_agent_parity_report": (
        "03-onnx-agent-parity",
        "Produce the canonical production-candidate ML-3 agent parity report before ML-5 can claim platform replay quality; "
        "existing synthetic agent-side evidence is context only.",
    ),
    "missing_env:TAMANDUA_ML_API_KEY": ("04-service-benchmark", "Provide API auth before guarded ML-4 live service benchmarking."),
    "wave2_ml4_readiness_blocked": ("04-service-benchmark", "Clear service readiness before ML-5 can depend on service evidence."),
    "missing_ml4_service_report": ("04-service-benchmark", "Produce service benchmark evidence before ML-5 replay."),
    "ml4_service_benchmark": ("04-service-benchmark", "Complete the live service benchmark before platform replay can depend on service evidence."),
    "missing_ml5_replay_outcomes": ("05-platform-replay", "Produce controlled replay outcomes before ML-5 benchmark execution."),
    "ml5_pipeline_report": ("05-platform-replay", "Produce full Tamandua replay benchmark evidence before platform-level ML claims."),
    "ml5_tamandua_replay": ("05-platform-replay", "Complete full Tamandua replay before platform-level ML claims."),
    "missing_env:TAMANDUA_ML_TRAINING_CUTOFF": ("06-cross-time-holdout", "Set the training cutoff before ML-6 holdout evaluation."),
    "missing_ml6_holdout_prediction_outcomes": ("06-cross-time-holdout", "Produce holdout prediction outcomes before ML-6 benchmark execution."),
    "ml6_cross_time_holdout": ("06-cross-time-holdout", "Complete cross-time holdout before robustness claims."),
}

TARGET_ORDER = {
    "manifest_publish_receipt_incomplete": 10,
    "wave1_governed_acquisition": 15,
    "missing_canonical_dataset_manifest": 20,
    "wave1_sanitized_manifest": 25,
    "wave2_ml1_readiness_blocked": 30,
    "missing_ml1_benchmark_report": 40,
    "missing_ml1_model_contract": 42,
    "missing_ml1_model_card": 44,
    "ml1_model_contract_and_card": 45,
    "missing_candidate_onnx_model": 50,
    "missing_candidate_onnx_metadata": 52,
    "rustc_below_minimum_for_agent_onnx_parity": 55,
    "wave2_ml2_ml3_readiness_blocked": 60,
    "missing_ml3_agent_parity_report": 70,
    "ml2_pytorch_onnx_parity": 72,
    "ml3_agent_onnx_parity": 74,
    "missing_env:TAMANDUA_ML_API_KEY": 80,
    "wave2_ml4_readiness_blocked": 90,
    "missing_ml4_service_report": 100,
    "ml4_service_benchmark": 105,
    "missing_ml5_replay_outcomes": 110,
    "ml5_pipeline_report": 112,
    "ml5_tamandua_replay": 115,
    "missing_env:TAMANDUA_ML_TRAINING_CUTOFF": 120,
    "missing_ml6_holdout_prediction_outcomes": 130,
    "ml6_cross_time_holdout": 140,
}

GROUPED_TARGETS = {
    "wave1_governed_acquisition": "manifest_publish_receipt_incomplete",
    "wave1_sanitized_manifest": "missing_canonical_dataset_manifest",
    "ml1_model_contract_and_card": "missing_ml1_benchmark_report",
}

WAVE1_MANIFEST_PUBLICATION_EVIDENCE = {
    "manifest_publish_receipt_incomplete": [
        "docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-pre-execution-checklist.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-operator-go-no-go-summary.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
    ],
    "missing_canonical_dataset_manifest": [
        "docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-pre-execution-checklist.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-operator-go-no-go-summary.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json",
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


def normalize_ref(path: Path | str) -> Path:
    value = Path(str(path))
    if not value.is_absolute():
        value = ROOT / value
    return value.expanduser().resolve()


def refs_match(left: Path | str, right: Path | str) -> bool:
    return normalize_ref(left) == normalize_ref(right)


def phase_for(item: dict[str, Any]) -> tuple[str, str]:
    target = str(item["blocker"] if str(item["blocker"]).startswith("missing_env:") else item["target"])
    return PHASES.get(target, ("99-manual-review", f"Manual review required for blocker target `{target}`."))


def grouping_target_for(item: dict[str, Any]) -> str:
    target = str(item["blocker"] if str(item["blocker"]).startswith("missing_env:") else item["target"])
    return GROUPED_TARGETS.get(target, target)


def evidence_for_target(target: str, items: list[dict[str, Any]]) -> list[str]:
    evidence = {path for item in items for path in item.get("evidence_paths", [])}
    evidence.update(WAVE1_MANIFEST_PUBLICATION_EVIDENCE.get(target, []))
    return sorted(evidence)


def evidence_status(path: str) -> str:
    resolved = normalize_ref(path)
    name = resolved.name
    if not resolved.exists():
        return "missing"
    if name.endswith(".template.json"):
        return "template_only"
    if name == "20260604T-ml-wave1-manifest-publish-receipt.json":
        try:
            receipt = load_json(resolved)
        except (OSError, ValueError, json.JSONDecodeError):
            return "blocked_artifact"
        if bool(receipt.get("published")) is not True or bool(receipt.get("complete")) is not True:
            return "blocked_artifact"
        return "production_evidence"
    if name.startswith("ml-prod-candidate-v1-"):
        return "candidate_required_artifact"
    return "coordination_only"


def evidence_items_for_paths(paths: list[str]) -> list[dict[str, Any]]:
    items = []
    for path in paths:
        status = evidence_status(path)
        items.append(
            {
                "path": path,
                "present": normalize_ref(path).exists(),
                "evidence_status": status,
                "evidence_usable_for_goal": status not in NON_GOAL_EVIDENCE_STATUSES,
                "claim_boundary": "Critical-path evidence reference only; not sufficient goal proof without governed execution.",
            }
        )
    return items


def resolution_plans_for_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    plans = []
    seen: set[tuple[str, str, str]] = set()
    for item in sorted(items, key=lambda item: int(item["priority"])):
        plan = item.get("resolution_plan", {})
        if not isinstance(plan, dict):
            continue
        if not {"kind", "command_available", "operator_note"}.issubset(plan):
            continue
        key = (
            str(plan.get("kind")),
            str(plan.get("validation_command")),
            str(plan.get("execute_command")),
        )
        if key in seen:
            continue
        seen.add(key)
        plans.append(
            {
                "kind": plan["kind"],
                "command_available": bool(plan["command_available"]),
                "validation_command": plan.get("validation_command"),
                "execute_command": plan.get("execute_command"),
                "execute_guard_env": plan.get("execute_guard_env"),
                "operator_note": plan["operator_note"],
                "source_pending_item_ids": [
                    str(source_item["unblock_id"])
                    for source_item in sorted(items, key=lambda source_item: int(source_item["priority"]))
                    if source_item.get("resolution_plan") == plan
                ],
            }
        )
    return plans


def category_counts(items: list[dict[str, Any]], *, resolved: bool) -> dict[str, int]:
    counts = {category: 0 for category in CATEGORY_NAMES}
    for item in items:
        if bool(item.get("resolved")) == resolved:
            category = str(item.get("category", "other"))
            counts[category if category in counts else "other"] += 1
    return counts


def read_category_counts(summary: dict[str, Any], field: str) -> dict[str, int]:
    values = summary.get(field, {}) if isinstance(summary.get(field), dict) else {}
    return {category: int(values.get(category, 0)) for category in CATEGORY_NAMES}


def goal_snapshot_from_status(status: dict[str, Any]) -> dict[str, Any]:
    summary = status.get("source", {}).get("source_status_summary", {})
    if not isinstance(summary, dict):
        raise ValueError("benchmark unblock validation status source_status_summary must be an object")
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


def build_report(*, report_id: str, rollup_path: Path, status_path: Path) -> dict[str, Any]:
    rollup_mode = validate_contract(rollup_path, ML_BENCHMARK_LANE_ROLLUP_SCHEMA, validate_ml_benchmark_lane_rollup)
    status_mode = validate_contract(status_path, ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_SCHEMA, validate_ml_benchmark_unblock_validation_status)
    rollup = load_json(rollup_path)
    status = load_json(status_path)
    goal_snapshot = goal_snapshot_from_status(status)

    rollup_source = rollup.get("source", {}) if isinstance(rollup.get("source"), dict) else {}
    rollup_source_alignment = (
        rollup_source.get("source_alignment", {})
        if isinstance(rollup_source.get("source_alignment"), dict)
        else {}
    )
    source_alignment = {
        "critical_path_status_matches_rollup_status": refs_match(
            rollup_source.get("benchmark_unblock_validation_status", ""),
            status_path,
        ),
        "rollup_source_alignment_verified": bool(rollup_source_alignment) and all(
            bool(value) for value in rollup_source_alignment.values()
        ),
    }
    if not all(source_alignment.values()):
        raise ValueError(f"benchmark critical path source alignment failed: {source_alignment}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_pending_ids: list[str] = []
    for item in status["items"]:
        if not item["resolved"]:
            source_pending_ids.append(str(item["unblock_id"]))
            key = grouping_target_for(item)
            grouped[key].append(item)

    steps: list[dict[str, Any]] = []
    for target, items in grouped.items():
        phase, reason = phase_for(items[0])
        lanes = sorted({str(item["lane_id"]) for item in items})
        evidence_paths = evidence_for_target(target, items)
        evidence_items = evidence_items_for_paths(evidence_paths)
        resolution_plans = resolution_plans_for_items(items)
        step_pending_by_category = category_counts(items, resolved=False)
        steps.append(
            {
                "step": 0,
                "phase": phase,
                "category": items[0]["category"],
                "pending_by_category": step_pending_by_category,
                "target": target,
                "pending_item_ids": [str(item["unblock_id"]) for item in sorted(items, key=lambda item: int(item["priority"]))],
                "impacted_lanes": lanes,
                "lane_count": len(lanes),
                "evidence_paths": evidence_paths,
                "evidence_items": evidence_items,
                "evidence_item_count": len(evidence_items),
                "evidence_usable_for_goal": sum(1 for item in evidence_items if item["evidence_usable_for_goal"]),
                "resolution_plans": resolution_plans,
                "resolution_plan_count": len(resolution_plans),
                "resolution_command_available_count": sum(
                    1 for plan in resolution_plans if plan["command_available"] is True
                ),
                "why_now": reason,
                "claim_boundary": "Coordination-only blocker ordering; this step is not execution evidence.",
            }
        )
    steps.sort(key=lambda step: (step["phase"], TARGET_ORDER.get(str(step["target"]), 999), -step["lane_count"], step["target"]))
    for index, step in enumerate(steps, start=1):
        step["step"] = index

    impacted_lanes = {lane for step in steps for lane in step["impacted_lanes"]}
    phases = [step["phase"] for step in steps]
    covered_pending_ids = sorted({item_id for step in steps for item_id in step["pending_item_ids"]})
    source_pending_ids_sorted = sorted(source_pending_ids)
    phase_ids = list(dict.fromkeys(phases))
    rollup_summary = rollup.get("summary", {}) if isinstance(rollup.get("summary"), dict) else {}
    status_summary = status.get("summary", {}) if isinstance(status.get("summary"), dict) else {}
    upstream_ready_validation_only = int(status_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(status_summary.get("upstream_blocked", 0))
    for field, expected in {
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "contract_packets_validated": int(status_summary.get("contract_packets_validated", 0)),
    }.items():
        if int(rollup_summary.get(field, -1)) != expected:
            raise ValueError(
                "benchmark critical path upstream summary does not match lane rollup: "
                f"{field} status={expected} rollup={rollup_summary.get(field)}"
            )
    for field, expected in {
        "contract_packets_all_validated": True,
        "next_operator_publication_decision": "hold_do_not_push",
        "ml2_ml3_agent_smoke_unblocks_production": False,
    }.items():
        if status_summary.get(field) != expected or rollup_summary.get(field) != expected:
            raise ValueError(
                "benchmark critical path contract packet coverage does not match lane rollup: "
                f"{field} status={status_summary.get(field)} rollup={rollup_summary.get(field)}"
            )
    pending_by_category = category_counts(status["items"], resolved=False)
    resolved_by_category = category_counts(status["items"], resolved=True)
    rollup_pending_by_category = read_category_counts(rollup_summary, "pending_by_category")
    status_pending_by_category = read_category_counts(status_summary, "pending_by_category")
    status_resolved_by_category = read_category_counts(status_summary, "resolved_by_category")
    if pending_by_category != rollup_pending_by_category or pending_by_category != status_pending_by_category:
        raise ValueError(
            "benchmark critical path pending category totals do not match source artifacts: "
            f"derived={pending_by_category} rollup={rollup_pending_by_category} status={status_pending_by_category}"
        )
    if resolved_by_category != status_resolved_by_category:
        raise ValueError(
            "benchmark critical path resolved category totals do not match status artifact: "
            f"derived={resolved_by_category} status={status_resolved_by_category}"
        )
    source_status_summary = {
        "benchmark_lane_rollup_validation": rollup_mode,
        "benchmark_unblock_validation_status_validation": status_mode,
        "rollup_validated": rollup_mode in {"jsonschema+built-in", "built-in"},
        "status_validated": status_mode in {"jsonschema+built-in", "built-in"},
        "source_alignment_verified": all(source_alignment.values()),
        "rollup_pending_items": int(rollup_summary.get("total_pending_items", len(source_pending_ids_sorted))),
        "status_pending_items": int(status_summary.get("pending", len(source_pending_ids_sorted))),
        "pending_items": len(source_pending_ids_sorted),
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "contract_packets_all_validated": bool(status_summary.get("contract_packets_all_validated", False)),
        "contract_packets_validated": int(status_summary.get("contract_packets_validated", 0)),
        "next_operator_publication_decision": str(status_summary.get("next_operator_publication_decision", "unknown")),
        "ml2_ml3_agent_smoke_unblocks_production": bool(
            status_summary.get("ml2_ml3_agent_smoke_unblocks_production", True)
        ),
        "pending_item_ids": source_pending_ids_sorted,
        "pending_items_covered": len(covered_pending_ids),
        "covered_pending_item_ids": covered_pending_ids,
        "critical_path_steps": len(steps),
        "critical_path_targets": len({str(step["target"]) for step in steps}),
        "phase_count": len(phase_ids),
        "phase_ids": phase_ids,
        "lanes_impacted": len(impacted_lanes),
        "impacted_lane_ids": sorted(impacted_lanes),
        "evidence_path_count": sum(len(step["evidence_paths"]) for step in steps),
        "evidence_item_count": sum(int(step["evidence_item_count"]) for step in steps),
        "evidence_usable_for_goal": sum(int(step["evidence_usable_for_goal"]) for step in steps),
        "resolution_plan_count": sum(int(step["resolution_plan_count"]) for step in steps),
        "resolution_command_available_count": sum(int(step["resolution_command_available_count"]) for step in steps),
        "steps_with_resolution_command": sum(1 for step in steps if int(step["resolution_command_available_count"]) > 0),
        "standalone_detection_surface_covered": bool(rollup_summary.get("standalone_detection_surface_covered")),
        "agent_onnx_detection_surface_covered": bool(rollup_summary.get("agent_onnx_detection_surface_covered")),
        "tamandua_detection_surface_covered": bool(rollup_summary.get("tamandua_detection_surface_covered")),
        "benchmark_detection_surface_contract_ready": bool(
            rollup_summary.get("benchmark_detection_surface_contract_ready")
        ),
        **goal_snapshot,
    }
    return {
        "api_version": "tamandua.io/ml-benchmark-critical-path/v1",
        "kind": "MLBenchmarkCriticalPath",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-critical-path",
            "claim_boundary": (
                "No-execution ML benchmark critical path only. It orders existing blockers without running "
                "launchers, acquisition, publication, training, inference, benchmarks, or live services."
            ),
        },
        "source": {
            "benchmark_lane_rollup": str(rollup_path),
            "benchmark_lane_rollup_validation": rollup_mode,
            "benchmark_unblock_validation_status": str(status_path),
            "benchmark_unblock_validation_status_validation": status_mode,
            "source_alignment": source_alignment,
            "source_status_summary": source_status_summary,
        },
        "summary": {
            "total_steps": len(steps),
            "pending_items_covered": sum(len(step["pending_item_ids"]) for step in steps),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "contract_packets_all_validated": bool(status_summary.get("contract_packets_all_validated", False)),
            "contract_packets_validated": int(status_summary.get("contract_packets_validated", 0)),
            "next_operator_publication_decision": str(status_summary.get("next_operator_publication_decision", "unknown")),
            "ml2_ml3_agent_smoke_unblocks_production": bool(
                status_summary.get("ml2_ml3_agent_smoke_unblocks_production", True)
            ),
            "lanes_impacted": len(impacted_lanes),
            "evidence_item_count": source_status_summary["evidence_item_count"],
            "evidence_usable_for_goal": source_status_summary["evidence_usable_for_goal"],
            "resolution_plan_count": source_status_summary["resolution_plan_count"],
            "resolution_command_available_count": source_status_summary["resolution_command_available_count"],
            "steps_with_resolution_command": source_status_summary["steps_with_resolution_command"],
            "standalone_detection_surface_covered": source_status_summary["standalone_detection_surface_covered"],
            "agent_onnx_detection_surface_covered": source_status_summary["agent_onnx_detection_surface_covered"],
            "tamandua_detection_surface_covered": source_status_summary["tamandua_detection_surface_covered"],
            "benchmark_detection_surface_contract_ready": source_status_summary[
                "benchmark_detection_surface_contract_ready"
            ],
            "goal_complete": goal_snapshot["goal_complete"],
            "completion_state": goal_snapshot["completion_state"],
            "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
            "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
            "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
            "first_phase": phases[0] if phases else "",
            "last_phase": phases[-1] if phases else "",
        },
        "critical_path": steps,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Critical Path",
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
    lines.extend(["", "## Critical Path", ""])
    for step in report["critical_path"]:
        lines.append(
            f"{step['step']}. `{step['phase']}` target=`{step['target']}` "
            f"lanes={','.join(step['impacted_lanes'])} items={','.join(step['pending_item_ids'])}"
        )
        lines.append(f"   - {step['why_now']}")
        lines.append(
            f"   - evidence_items={step['evidence_item_count']} "
            f"usable_for_goal={step['evidence_usable_for_goal']}"
        )
        lines.append(
            f"   - resolution_plans={step['resolution_plan_count']} "
            f"command_available={step['resolution_command_available_count']}"
        )
        for plan in step.get("resolution_plans", []):
            lines.append(
                f"   - resolution_plan kind=`{plan['kind']}` command_available=`{plan['command_available']}` "
                f"guard=`{plan.get('execute_guard_env')}`"
            )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollup", type=Path, default=DEFAULT_ROLLUP)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json")
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.md",
    )
    parser.add_argument("--report-id", default="20260621T_ml_benchmark_critical_path_post_onnx_runtime")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(report_id=args.report_id, rollup_path=args.rollup, status_path=args.status)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_critical_path=steps:{report['summary']['total_steps']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
