#!/usr/bin/env python3
"""
Evaluate current resolution state for each ML benchmark unblock item.

This is no-execution coordination evidence. It validates the benchmark unblock
queue and handoff artifacts, inspects expected evidence files and env presence,
and does not run launchers, acquisition, manifest publication, training,
inference, benchmarks, or live services.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("TAMANDUA_ROOT", Path(__file__).resolve().parents[3]))
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    ML_BENCHMARK_UNBLOCK_HANDOFF_BUNDLE_SCHEMA,
    ML_BENCHMARK_UNBLOCK_HANDOFF_CONSISTENCY_SCHEMA,
    ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA,
    ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
    ML_NEXT_OPERATOR_PACKET_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    WAVE2_ML2_ML3_OPERATOR_GO_NO_GO_SUMMARY_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    WAVE2_ML2_ML3_READINESS_SCHEMA,
    WAVE2_ML4_READINESS_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_unblock_handoff_bundle,
    validate_ml_benchmark_unblock_handoff_consistency,
    validate_ml_benchmark_unblock_queue,
    validate_ml_next_gate_authorization_packet,
    validate_ml_next_operator_packet,
    validate_wave1_manifest_publish_receipt,
    validate_wave2_ml2_ml3_operator_go_no_go_summary,
    validate_wave2_ml1_readiness,
    validate_wave2_ml2_ml3_readiness,
    validate_wave2_ml4_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_QUEUE = DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-queue-post-win-template-gate-threading.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-bundle.json"
DEFAULT_CONSISTENCY = DEFAULT_RUNS / "20260604T-ml-benchmark-unblock-handoff-consistency.json"
DEFAULT_NEXT_GATE_AUTHORIZATION_PACKET = (
    DEFAULT_RUNS / "20260621T-ml-next-gate-authorization-post-win-template-gate-threading-governed.json"
)
DEFAULT_NEXT_OPERATOR_PACKET = DEFAULT_RUNS / "20260621T-ml-next-operator-post-win-template-gate-threading-packet.json"
DEFAULT_ML2_ML3_AGENT_SMOKE_GO_NO_GO = (
    DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading-go-no-go.json"
)

PLACEHOLDERS = {
    "TAMANDUA_ML_API_KEY": "<ml-service-api-key>",
    "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>",
}

CATEGORY_NAMES = ("dependency", "artifact", "env", "other")

EVIDENCE_TARGETS = {
    "manifest_publish_receipt_incomplete": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
    "wave2_ml1_readiness_blocked": ["docs/benchmarks/runs/20260604T-ml-wave2-ml1-readiness-probe.json"],
    "wave2_ml2_ml3_readiness_blocked": ["docs/benchmarks/runs/20260604T-ml-wave2-ml2-ml3-readiness-probe.json"],
    "wave2_ml4_readiness_blocked": ["docs/benchmarks/runs/20260604T-ml-wave2-ml4-readiness-probe.json"],
    "missing_canonical_dataset_manifest": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
    "missing_candidate_onnx_model": ["docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx"],
    "missing_candidate_onnx_metadata": ["docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json"],
    "missing_ml1_benchmark_report": ["docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json"],
    "missing_ml1_model_contract": ["docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"],
    "missing_ml1_model_card": ["docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md"],
    "missing_ml3_agent_parity_report": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json",
        "docs/benchmarks/runs/20260620T-ml3-agent-parity-with-win-template.json",
        "docs/benchmarks/runs/20260621T-ml3-agent-parity-with-win-template-local-inference.json",
    ],
    "missing_ml4_service_report": ["docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json"],
    "missing_ml5_replay_outcomes": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.template.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.template.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.json",
    ],
    "missing_ml6_holdout_prediction_outcomes": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-results.template.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.template.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-results.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json"
    ],
    "wave1_governed_acquisition": [
        "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
    ],
    "wave1_sanitized_manifest": [
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    ],
    "ml1_model_contract_and_card": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md",
    ],
    "ml2_pytorch_onnx_parity": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx",
        "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml2-parity.json",
    ],
    "ml3_agent_onnx_parity": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx",
        "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json",
    ],
    "ml4_service_benchmark": ["docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json"],
    "ml5_pipeline_report": ["docs/benchmarks/runs/ml-prod-candidate-v1-ml5-pipeline.json"],
    "ml5_tamandua_replay": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-pipeline.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.json",
    ],
    "ml6_cross_time_holdout": [
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-predictions.json",
        "docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout.json",
    ],
}

DEPENDENCY_GATES = {
    "manifest_publish_receipt_incomplete": (
        "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
        "manifest_publish_complete",
        WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
        validate_wave1_manifest_publish_receipt,
    ),
    "wave2_ml1_readiness_blocked": (
        "docs/benchmarks/runs/20260604T-ml-wave2-ml1-readiness-probe.json",
        "ready_for_ml1_candidate",
        WAVE2_ML1_READINESS_SCHEMA,
        validate_wave2_ml1_readiness,
    ),
    "wave2_ml2_ml3_readiness_blocked": (
        "docs/benchmarks/runs/20260604T-ml-wave2-ml2-ml3-readiness-probe.json",
        "ready_for_ml2_ml3_parity",
        WAVE2_ML2_ML3_READINESS_SCHEMA,
        validate_wave2_ml2_ml3_readiness,
    ),
    "wave2_ml4_readiness_blocked": (
        "docs/benchmarks/runs/20260604T-ml-wave2-ml4-readiness-probe.json",
        "ready_for_ml4_service_benchmark",
        WAVE2_ML4_READINESS_SCHEMA,
        validate_wave2_ml4_readiness,
    ),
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


def repo_display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def env_present(name: str, environ: dict[str, str]) -> bool:
    value = environ.get(name, "")
    return bool(value.strip()) and value != PLACEHOLDERS.get(name) and not value.startswith("<")


def evidence_paths_for(item: dict[str, Any]) -> list[str]:
    return list(EVIDENCE_TARGETS.get(str(item["target"]), []))


def fallback_resolution_plan(category: str, target: str) -> dict[str, Any]:
    return {
        "kind": category,
        "command_available": False,
        "validation_command": None,
        "execute_command": None,
        "execute_guard_env": None,
        "operator_note": f"No direct resolution command exposed for `{target}`.",
    }


def goal_snapshot_from_queue(queue: dict[str, Any]) -> dict[str, Any]:
    summary = queue.get("source", {}).get("source_status_summary", {})
    if not isinstance(summary, dict):
        raise ValueError("benchmark unblock queue source_status_summary must be an object")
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


def dependency_gate_state(target: str) -> tuple[bool, str, list[str]]:
    gate = DEPENDENCY_GATES.get(target)
    if gate is None:
        return False, f"no dependency gate mapping for blocker target: {target}", []
    path_str, field, schema, validator = gate
    path = repo_path(path_str)
    if not path.exists():
        return False, f"dependency gate file missing: {path_str}", [path_str]
    try:
        mode = validate_contract(path, schema, validator)
    except ContractError as exc:
        return False, f"dependency gate contract invalid: {path_str}: {exc}", [path_str]
    data = load_json(path)
    resolved = bool(data.get(field))
    blockers = data.get("blockers", [])
    blocker_detail = f"; blockers={blockers}" if blockers else ""
    return resolved, f"dependency gate {field}={resolved}: {path_str} ({mode}){blocker_detail}", [path_str]


def contract_packet_coverage(
    next_gate_authorization_packet: Path,
    next_operator_packet: Path,
    ml2_ml3_agent_smoke_go_no_go: Path,
) -> dict[str, Any]:
    next_gate_mode = validate_contract(
        next_gate_authorization_packet,
        ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
        validate_ml_next_gate_authorization_packet,
    )
    next_operator_mode = validate_contract(
        next_operator_packet,
        ML_NEXT_OPERATOR_PACKET_SCHEMA,
        validate_ml_next_operator_packet,
    )
    ml2_ml3_agent_smoke_mode = validate_contract(
        ml2_ml3_agent_smoke_go_no_go,
        WAVE2_ML2_ML3_OPERATOR_GO_NO_GO_SUMMARY_SCHEMA,
        validate_wave2_ml2_ml3_operator_go_no_go_summary,
    )
    next_operator = load_json(next_operator_packet)
    agent_smoke = load_json(ml2_ml3_agent_smoke_go_no_go)
    operator_decision = next_operator["operator_decision"]
    smoke_decision = agent_smoke["operator_decision"]
    smoke_context = agent_smoke["agent_smoke_context"]
    smoke_source_summary = agent_smoke["source_status_summary"]
    modes = [next_gate_mode, next_operator_mode, ml2_ml3_agent_smoke_mode]
    validated = sum(1 for mode in modes if mode in {"jsonschema+built-in", "built-in"})
    return {
        "next_gate_authorization_packet": repo_display_path(next_gate_authorization_packet),
        "next_gate_authorization_packet_validation": next_gate_mode,
        "next_operator_packet": repo_display_path(next_operator_packet),
        "next_operator_packet_validation": next_operator_mode,
        "ml2_ml3_agent_smoke_go_no_go": repo_display_path(ml2_ml3_agent_smoke_go_no_go),
        "ml2_ml3_agent_smoke_go_no_go_validation": ml2_ml3_agent_smoke_mode,
        "contract_packet_count": len(modes),
        "contract_packets_validated": validated,
        "contract_packets_all_validated": validated == len(modes),
        "next_operator_publication_decision": str(operator_decision["publication_decision"]),
        "next_operator_ready_for_guarded_execution": bool(operator_decision["ready_for_guarded_execution"]),
        "next_operator_blocker_count": len(operator_decision["blockers"]),
        "ml2_ml3_agent_smoke_decision": str(smoke_decision["decision"]),
        "ml2_ml3_agent_smoke_unblocks_production": bool(
            smoke_context["smoke_agent_side_evidence_unblocks_production"]
        ),
        "ml2_ml3_agent_smoke_valid": bool(smoke_source_summary["agent_smoke_evidence_valid"]),
    }


def evaluate_item(item: dict[str, Any], environ: dict[str, str]) -> dict[str, Any]:
    category = item["category"]
    evidence_paths = evidence_paths_for(item)
    unknown_target = False
    if category == "dependency":
        primary_resolved, detail, gate_paths = dependency_gate_state(str(item["target"]))
        evidence_paths = sorted(set(evidence_paths + gate_paths))
        unknown_target = not evidence_paths
    elif category == "artifact":
        if evidence_paths:
            existing = [path for path in evidence_paths if repo_path(path).exists()]
            primary_resolved = len(existing) == len(evidence_paths)
            detail = (
                f"evidence paths present={len(existing)}/{len(evidence_paths)}: "
                + ", ".join(evidence_paths)
            )
        else:
            primary_resolved = False
            unknown_target = True
            detail = f"no evidence path mapping for blocker target: {item['target']}"
    elif category == "env":
        primary_resolved = env_present(str(item["target"]), environ)
        detail = f"env present={primary_resolved}: {item['target']}"
    else:
        primary_resolved = False
        unknown_target = True
        detail = f"manual review required for blocker: {item['blocker']}"

    return {
        "unblock_id": item["unblock_id"],
        "lane_id": item["lane_id"],
        "scope": item["scope"],
        "parallel_group": item["parallel_group"],
        "category": category,
        "target": item["target"],
        "blocker": item["blocker"],
        "priority": item["priority"],
        "primary_resolved": primary_resolved,
        "evidence_paths": evidence_paths,
        "resolved": primary_resolved and not unknown_target,
        "resolution_state": "resolved" if primary_resolved and not unknown_target else "pending",
        "resolution_plan": item.get("resolution_plan") or fallback_resolution_plan(str(category), str(item["target"])),
        "detail": detail,
    }


def category_counts(items: list[dict[str, Any]], *, resolved: bool) -> dict[str, int]:
    counts = {category: 0 for category in CATEGORY_NAMES}
    for item in items:
        if bool(item["resolved"]) == resolved:
            category = str(item["category"])
            counts[category] = counts.get(category, 0) + 1
    return counts


def build_report(
    *,
    report_id: str,
    queue_path: Path,
    bundle_path: Path,
    consistency_path: Path,
    next_gate_authorization_packet: Path,
    next_operator_packet: Path,
    ml2_ml3_agent_smoke_go_no_go: Path,
    environ: dict[str, str],
) -> dict[str, Any]:
    queue_mode = validate_contract(queue_path, ML_BENCHMARK_UNBLOCK_QUEUE_SCHEMA, validate_ml_benchmark_unblock_queue)
    bundle_mode = validate_contract(
        bundle_path,
        ML_BENCHMARK_UNBLOCK_HANDOFF_BUNDLE_SCHEMA,
        validate_ml_benchmark_unblock_handoff_bundle,
    )
    consistency_mode = validate_contract(
        consistency_path,
        ML_BENCHMARK_UNBLOCK_HANDOFF_CONSISTENCY_SCHEMA,
        validate_ml_benchmark_unblock_handoff_consistency,
    )
    queue = load_json(queue_path)
    goal_snapshot = goal_snapshot_from_queue(queue)
    consistency = load_json(consistency_path)
    items = [evaluate_item(item, environ) for item in queue["items"]]
    pending = [item for item in items if not item["resolved"]]
    resolved = [item for item in items if item["resolved"]]
    pending_ids = [str(item["unblock_id"]) for item in pending]
    resolved_ids = [str(item["unblock_id"]) for item in resolved]
    pending_by_category = category_counts(items, resolved=False)
    resolved_by_category = category_counts(items, resolved=True)
    evidence_path_count = sum(len(item["evidence_paths"]) for item in items)
    evidence_mapped_items = sum(1 for item in items if item["evidence_paths"])
    resolution_command_exposed = sum(1 for item in items if item["resolution_plan"]["command_available"] is True)
    resolution_command_missing = len(items) - resolution_command_exposed
    consistency_summary = consistency.get("summary", {})
    consistency_source_summary = (
        consistency.get("source_status_summary", {})
        if isinstance(consistency.get("source_status_summary"), dict)
        else {}
    )
    upstream_ready_validation_only = int(consistency_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(consistency_summary.get("upstream_blocked", 0))
    packet_coverage = contract_packet_coverage(
        next_gate_authorization_packet,
        next_operator_packet,
        ml2_ml3_agent_smoke_go_no_go,
    )
    source_status_summary = {
        "benchmark_unblock_queue_validation": queue_mode,
        "benchmark_unblock_handoff_bundle_validation": bundle_mode,
        "benchmark_unblock_handoff_consistency_validation": consistency_mode,
        "queue_validated": queue_mode in {"jsonschema+built-in", "built-in"},
        "handoff_bundle_validated": bundle_mode in {"jsonschema+built-in", "built-in"},
        "handoff_consistency_validated": consistency_mode in {"jsonschema+built-in", "built-in"},
        "handoff_consistency_passed": bool(consistency.get("consistent")),
        "handoff_validation_commands_preserved": bool(
            consistency_source_summary.get("validation_commands_preserved")
        ),
        "source_queue_items": len(queue["items"]),
        "status_items": len(items),
        "resolved_items": len(resolved),
        "pending_items": len(pending),
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "dependency_pending": sum(1 for item in pending if item["category"] == "dependency"),
        "artifact_pending": sum(1 for item in pending if item["category"] == "artifact"),
        "env_pending": sum(1 for item in pending if item["category"] == "env"),
        "unknown_evidence_targets": sum(
            1 for item in items if item["category"] in {"dependency", "artifact"} and not item["evidence_paths"]
        ),
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "evidence_mapped_items": evidence_mapped_items,
        "evidence_path_count": evidence_path_count,
        "items_with_resolution_command_exposure": resolution_command_exposed,
        "items_without_resolution_command_exposure": resolution_command_missing,
        "contract_packet_coverage": packet_coverage,
        "contract_packets_all_validated": packet_coverage["contract_packets_all_validated"],
        "contract_packets_validated": packet_coverage["contract_packets_validated"],
        "next_operator_publication_decision": packet_coverage["next_operator_publication_decision"],
        "ml2_ml3_agent_smoke_unblocks_production": packet_coverage["ml2_ml3_agent_smoke_unblocks_production"],
        "pending_item_ids": pending_ids,
        "resolved_item_ids": resolved_ids,
        **goal_snapshot,
    }

    return {
        "api_version": "tamandua.io/ml-benchmark-unblock-validation-status/v1",
        "kind": "MLBenchmarkUnblockValidationStatus",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-unblock-validation-status",
            "claim_boundary": (
                "No-execution ML benchmark unblock validation status only. It inspects queue, "
                "handoff consistency, expected evidence paths, and env presence without running "
                "launchers, acquisition, publication, training, inference, benchmarks, or live services."
            ),
        },
        "source": {
            "benchmark_unblock_queue": repo_display_path(queue_path),
            "benchmark_unblock_queue_validation": queue_mode,
            "benchmark_unblock_handoff_bundle": repo_display_path(bundle_path),
            "benchmark_unblock_handoff_bundle_validation": bundle_mode,
            "benchmark_unblock_handoff_consistency": repo_display_path(consistency_path),
            "benchmark_unblock_handoff_consistency_validation": consistency_mode,
            "source_status_summary": source_status_summary,
        },
        "summary": {
            "total_items": len(items),
            "resolved": len(resolved),
            "pending": len(pending),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "dependency_pending": sum(1 for item in pending if item["category"] == "dependency"),
            "artifact_pending": sum(1 for item in pending if item["category"] == "artifact"),
            "env_pending": sum(1 for item in pending if item["category"] == "env"),
            "unknown_evidence_targets": sum(
                1 for item in items if item["category"] in {"dependency", "artifact"} and not item["evidence_paths"]
            ),
            "items_with_resolution_command_exposure": resolution_command_exposed,
            "items_without_resolution_command_exposure": resolution_command_missing,
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "contract_packets_all_validated": packet_coverage["contract_packets_all_validated"],
            "contract_packets_validated": packet_coverage["contract_packets_validated"],
            "next_operator_publication_decision": packet_coverage["next_operator_publication_decision"],
            "ml2_ml3_agent_smoke_unblocks_production": packet_coverage["ml2_ml3_agent_smoke_unblocks_production"],
            "goal_complete": goal_snapshot["goal_complete"],
            "completion_state": goal_snapshot["completion_state"],
            "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
            "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
            "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
        },
        "items": items,
        "next_pending_items": pending[:5],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Unblock Validation Status",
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
            f"- `{item['unblock_id']}` lane=`{item['lane_id']}` priority=`{item['priority']}` "
            f"category=`{item['category']}` state=`{item['resolution_state']}` target=`{item['target']}`"
        )
        lines.append(f"  - {item['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-unblock-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--consistency", type=Path, default=DEFAULT_CONSISTENCY)
    parser.add_argument("--next-gate-authorization-packet", type=Path, default=DEFAULT_NEXT_GATE_AUTHORIZATION_PACKET)
    parser.add_argument("--next-operator-packet", type=Path, default=DEFAULT_NEXT_OPERATOR_PACKET)
    parser.add_argument("--ml2-ml3-agent-smoke-go-no-go", type=Path, default=DEFAULT_ML2_ML3_AGENT_SMOKE_GO_NO_GO)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-post-win-template-gate-threading.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-post-win-template-gate-threading.md")
    parser.add_argument("--report-id", default="20260621T_ml_benchmark_unblock_validation_status_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            queue_path=args.benchmark_unblock_queue,
            bundle_path=args.bundle,
            consistency_path=args.consistency,
            next_gate_authorization_packet=args.next_gate_authorization_packet,
            next_operator_packet=args.next_operator_packet,
            ml2_ml3_agent_smoke_go_no_go=args.ml2_ml3_agent_smoke_go_no_go,
            environ=dict(os.environ),
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_unblock_validation_status=pending:{report['summary']['pending']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
