#!/usr/bin/env python3
"""
Roll up ML benchmark readiness by lane.

This no-execution artifact summarizes ML-0..ML-6 benchmark lanes using the
execution matrix plus benchmark unblock validation status. It does not run
launchers, acquisition, publication, training, inference, benchmarks, or live
services.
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
    ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA,
    ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_CONSISTENCY_SCHEMA,
    ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_execution_matrix,
    validate_ml_benchmark_unblock_validation_status,
    validate_ml_benchmark_unblock_validation_status_consistency,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MATRIX = DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.json"
DEFAULT_STATUS = DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-post-win-template-gate-threading.json"
DEFAULT_STATUS_CONSISTENCY = (
    DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-validation-status-consistency-post-win-template-gate-threading.json"
)
CATEGORY_NAMES = ("dependency", "artifact", "env", "other")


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


def lane_pending_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    counts = {category: 0 for category in CATEGORY_NAMES}
    for item in items:
        category = str(item.get("category", "other"))
        counts[category if category in counts else "other"] += 1
    return counts


def sum_lane_counts(lanes: list[dict[str, Any]]) -> dict[str, int]:
    counts = {category: 0 for category in CATEGORY_NAMES}
    for lane in lanes:
        lane_counts = lane["pending_by_category"]
        for category in CATEGORY_NAMES:
            counts[category] += int(lane_counts[category])
    return counts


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


def build_report(
    *,
    report_id: str,
    matrix_path: Path,
    status_path: Path,
    status_consistency_path: Path,
) -> dict[str, Any]:
    matrix_mode = validate_contract(matrix_path, ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA, validate_ml_benchmark_execution_matrix)
    status_mode = validate_contract(
        status_path,
        ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_SCHEMA,
        validate_ml_benchmark_unblock_validation_status,
    )
    status_consistency_mode = validate_contract(
        status_consistency_path,
        ML_BENCHMARK_UNBLOCK_VALIDATION_STATUS_CONSISTENCY_SCHEMA,
        validate_ml_benchmark_unblock_validation_status_consistency,
    )
    matrix = load_json(matrix_path)
    status = load_json(status_path)
    status_consistency = load_json(status_consistency_path)
    goal_snapshot = goal_snapshot_from_status(status)

    status_source = status.get("source", {}) if isinstance(status.get("source"), dict) else {}
    consistency_configuration = (
        status_consistency.get("configuration", {})
        if isinstance(status_consistency.get("configuration"), dict)
        else {}
    )
    source_alignment = {
        "status_source_matches_handoff_consistency": refs_match(
            status_source.get("benchmark_unblock_handoff_consistency", ""),
            consistency_configuration.get("benchmark_unblock_handoff_consistency", ""),
        ),
        "consistency_configuration_matches_status": refs_match(
            consistency_configuration.get("benchmark_unblock_validation_status", ""),
            status_path,
        ),
        "consistency_configuration_matches_queue": refs_match(
            consistency_configuration.get("benchmark_unblock_queue", ""),
            status_source.get("benchmark_unblock_queue", ""),
        ),
    }
    if not all(source_alignment.values()):
        raise ValueError(f"benchmark lane rollup source alignment failed: {source_alignment}")

    pending_by_lane: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in status["items"]:
        if not item["resolved"]:
            pending_by_lane[str(item["lane_id"])].append(item)

    lanes: list[dict[str, Any]] = []
    for lane in matrix["lanes"]:
        lane_id = str(lane["lane_id"])
        pending_items = sorted(pending_by_lane.get(lane_id, []), key=lambda item: int(item["priority"]))
        counts = lane_pending_counts(pending_items)
        ready_for_benchmark = lane["current_status"] in {"evidence_exists", "ready_validation_only"} and not pending_items
        lanes.append(
            {
                "lane_id": lane_id,
                "title": lane["title"],
                "scope": lane["scope"],
                "benchmark_modality": lane["benchmark_modality"],
                "parallel_group": lane["parallel_group"],
                "current_status": lane["current_status"],
                "ready_for_benchmark": ready_for_benchmark,
                "pending_total": len(pending_items),
                "pending_by_category": counts,
                "next_pending_items": [str(item["unblock_id"]) for item in pending_items[:3]],
                "execute_guard_env": lane["guarded_commands"]["execute_guard_env"],
                "claim_boundary": lane["claim_boundary"],
            }
        )
    ready_lane_ids = [str(lane["lane_id"]) for lane in lanes if lane["ready_for_benchmark"]]
    blocked_lane_ids = [str(lane["lane_id"]) for lane in lanes if str(lane["current_status"]).startswith("blocked")]
    standalone_detection_lane_ids = [
        str(lane["lane_id"])
        for lane in lanes
        if lane["benchmark_modality"]["mode"] == "standalone_model_detection"
    ]
    agent_onnx_detection_lane_ids = [
        str(lane["lane_id"])
        for lane in lanes
        if lane["benchmark_modality"]["requires_agent_onnx"] is True
    ]
    tamandua_detection_lane_ids = [
        str(lane["lane_id"])
        for lane in lanes
        if lane["benchmark_modality"]["requires_tamandua_integration"] is True
    ]
    pending_by_category = sum_lane_counts(lanes)
    status_summary = status.get("summary", {}) if isinstance(status.get("summary"), dict) else {}
    consistency_summary = (
        status_consistency.get("summary", {})
        if isinstance(status_consistency.get("summary"), dict)
        else {}
    )
    upstream_ready_validation_only = int(status_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(status_summary.get("upstream_blocked", 0))
    for field, expected in {
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "contract_packets_validated": int(status_summary.get("contract_packets_validated", 0)),
    }.items():
        if int(consistency_summary.get(field, -1)) != expected:
            raise ValueError(
                "benchmark lane rollup upstream summary does not match status consistency: "
                f"{field} status={expected} consistency={consistency_summary.get(field)}"
            )
    for field, expected in {
        "contract_packets_all_validated": True,
        "next_operator_publication_decision": "hold_do_not_push",
        "ml2_ml3_agent_smoke_unblocks_production": False,
    }.items():
        if status_summary.get(field) != expected or consistency_summary.get(field) != expected:
            raise ValueError(
                "benchmark lane rollup contract packet coverage does not match status consistency: "
                f"{field} status={status_summary.get(field)} consistency={consistency_summary.get(field)}"
            )
    status_pending_by_category = (
        status_summary.get("pending_by_category", {})
        if isinstance(status_summary.get("pending_by_category"), dict)
        else {}
    )
    if any(int(status_pending_by_category.get(category, -1)) != pending_by_category[category] for category in CATEGORY_NAMES):
        raise ValueError(
            "benchmark lane rollup pending category totals do not match status summary: "
            f"rollup={pending_by_category} status={status_pending_by_category}"
        )
    resolved_by_category = {
        category: int(
            (
                status_summary.get("resolved_by_category", {})
                if isinstance(status_summary.get("resolved_by_category"), dict)
                else {}
            ).get(category, 0)
        )
        for category in CATEGORY_NAMES
    }
    pending_item_ids = [
        str(item["unblock_id"])
        for lane in lanes
        for item in pending_by_lane.get(str(lane["lane_id"]), [])
    ]
    standalone_detection_surface_covered = len(standalone_detection_lane_ids) >= 1
    agent_onnx_detection_surface_covered = len(agent_onnx_detection_lane_ids) >= 1
    tamandua_detection_surface_covered = len(tamandua_detection_lane_ids) >= 1
    benchmark_detection_surface_contract_ready = (
        standalone_detection_surface_covered
        and agent_onnx_detection_surface_covered
        and tamandua_detection_surface_covered
    )
    source_status_summary = {
        "benchmark_execution_matrix_validation": matrix_mode,
        "benchmark_unblock_validation_status_validation": status_mode,
        "benchmark_unblock_validation_status_consistency_validation": status_consistency_mode,
        "matrix_validated": matrix_mode in {"jsonschema+built-in", "built-in"},
        "status_validated": status_mode in {"jsonschema+built-in", "built-in"},
        "status_consistency_validated": status_consistency_mode in {"jsonschema+built-in", "built-in"},
        "source_alignment_verified": all(source_alignment.values()),
        "source_status_pending_items": int(status.get("summary", {}).get("pending", len(pending_item_ids))),
        "rollup_pending_items": len(pending_item_ids),
        "pending_item_ids": pending_item_ids,
        "matrix_lanes": len(matrix["lanes"]),
        "rollup_lanes": len(lanes),
        "ready_lane_ids": ready_lane_ids,
        "blocked_lane_ids": blocked_lane_ids,
        "standalone_detection_lane_ids": standalone_detection_lane_ids,
        "agent_onnx_detection_lane_ids": agent_onnx_detection_lane_ids,
        "tamandua_detection_lane_ids": tamandua_detection_lane_ids,
        "ready_lanes": len(ready_lane_ids),
        "blocked_lanes": len(blocked_lane_ids),
        "standalone_detection_lanes": len(standalone_detection_lane_ids),
        "agent_onnx_detection_lanes": len(agent_onnx_detection_lane_ids),
        "tamandua_detection_lanes": len(tamandua_detection_lane_ids),
        "standalone_detection_surface_covered": standalone_detection_surface_covered,
        "agent_onnx_detection_surface_covered": agent_onnx_detection_surface_covered,
        "tamandua_detection_surface_covered": tamandua_detection_surface_covered,
        "benchmark_detection_surface_contract_ready": benchmark_detection_surface_contract_ready,
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "contract_packets_all_validated": bool(status_summary.get("contract_packets_all_validated", False)),
        "contract_packets_validated": int(status_summary.get("contract_packets_validated", 0)),
        "next_operator_publication_decision": str(status_summary.get("next_operator_publication_decision", "unknown")),
        "ml2_ml3_agent_smoke_unblocks_production": bool(
            status_summary.get("ml2_ml3_agent_smoke_unblocks_production", True)
        ),
        "pending_by_category": pending_by_category,
        "resolved_by_category": resolved_by_category,
        "dependency_pending": sum(lane["pending_by_category"]["dependency"] for lane in lanes),
        "artifact_pending": sum(lane["pending_by_category"]["artifact"] for lane in lanes),
        "env_pending": sum(lane["pending_by_category"]["env"] for lane in lanes),
        **goal_snapshot,
    }

    return {
        "api_version": "tamandua.io/ml-benchmark-lane-rollup/v1",
        "kind": "MLBenchmarkLaneRollup",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-lane-rollup",
            "claim_boundary": (
                "No-execution ML benchmark lane rollup only. It summarizes existing matrix and unblock status "
                "artifacts without running launchers, acquisition, publication, training, inference, benchmarks, "
                "or live services."
            ),
        },
        "source": {
            "benchmark_execution_matrix": str(matrix_path),
            "benchmark_execution_matrix_validation": matrix_mode,
            "benchmark_unblock_validation_status": str(status_path),
            "benchmark_unblock_validation_status_validation": status_mode,
            "benchmark_unblock_validation_status_consistency": str(status_consistency_path),
            "benchmark_unblock_validation_status_consistency_validation": status_consistency_mode,
            "source_alignment": source_alignment,
            "source_status_summary": source_status_summary,
        },
        "summary": {
            "total_lanes": len(lanes),
            "evidence_exists_lanes": sum(1 for lane in lanes if lane["current_status"] == "evidence_exists"),
            "blocked_lanes": sum(1 for lane in lanes if lane["current_status"].startswith("blocked")),
            "ready_lanes": sum(1 for lane in lanes if lane["ready_for_benchmark"]),
            "standalone_detection_lanes": len(standalone_detection_lane_ids),
            "agent_onnx_detection_lanes": len(agent_onnx_detection_lane_ids),
            "tamandua_detection_lanes": len(tamandua_detection_lane_ids),
            "standalone_detection_surface_covered": standalone_detection_surface_covered,
            "agent_onnx_detection_surface_covered": agent_onnx_detection_surface_covered,
            "tamandua_detection_surface_covered": tamandua_detection_surface_covered,
            "benchmark_detection_surface_contract_ready": benchmark_detection_surface_contract_ready,
            "total_pending_items": sum(lane["pending_total"] for lane in lanes),
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "contract_packets_all_validated": bool(status_summary.get("contract_packets_all_validated", False)),
            "contract_packets_validated": int(status_summary.get("contract_packets_validated", 0)),
            "next_operator_publication_decision": str(status_summary.get("next_operator_publication_decision", "unknown")),
            "ml2_ml3_agent_smoke_unblocks_production": bool(
                status_summary.get("ml2_ml3_agent_smoke_unblocks_production", True)
            ),
            "pending_by_category": pending_by_category,
            "resolved_by_category": resolved_by_category,
            "dependency_pending": sum(lane["pending_by_category"]["dependency"] for lane in lanes),
            "artifact_pending": sum(lane["pending_by_category"]["artifact"] for lane in lanes),
            "env_pending": sum(lane["pending_by_category"]["env"] for lane in lanes),
            "goal_complete": goal_snapshot["goal_complete"],
            "completion_state": goal_snapshot["completion_state"],
            "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
            "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
            "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
        },
        "lanes": lanes,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Lane Rollup",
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
    lines.extend(["", "## Lanes", ""])
    for lane in report["lanes"]:
        counts = lane["pending_by_category"]
        lines.append(
            f"- `{lane['lane_id']}` `{lane['scope']}` status=`{lane['current_status']}` "
            f"mode=`{lane['benchmark_modality']['mode']}` "
            f"ready=`{lane['ready_for_benchmark']}` pending=`{lane['pending_total']}` "
            f"dependency=`{counts['dependency']}` artifact=`{counts['artifact']}` env=`{counts['env']}`"
        )
        if lane["next_pending_items"]:
            lines.append(f"  - next: {', '.join(f'`{item}`' for item in lane['next_pending_items'])}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--status-consistency", type=Path, default=DEFAULT_STATUS_CONSISTENCY)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json")
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.md",
    )
    parser.add_argument("--report-id", default="20260621T_ml_benchmark_lane_rollup_post_onnx_runtime")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            matrix_path=args.matrix,
            status_path=args.status,
            status_consistency_path=args.status_consistency,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_lane_rollup=pending:{report['summary']['total_pending_items']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
