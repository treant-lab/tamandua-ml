#!/usr/bin/env python3
"""Build a no-execution environment preflight for guarded Wave 1 acquisition."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    WAVE1_PRE_EXECUTION_CHECKLIST_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_wave1_pre_execution_checklist,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_CHECKLIST = DEFAULT_RUNS / "20260604T-ml-wave1-pre-execution-checklist.json"
DEFAULT_SOURCE_DECISION = DEFAULT_RUNS / "20260620T-ml-wave1-source-decision-secret-hardened.json"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260604T-ml-wave1-execution-environment-preflight.json"
DEFAULT_MARKDOWN = DEFAULT_RUNS / "20260604T-ml-wave1-execution-environment-preflight.md"
MIN_GUARDED_EXECUTION_FREE_BYTES = 50 * 1024 * 1024 * 1024
MALWAREBAZAAR_AUTH_KEY_ENV = "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
VIRUSSHARE_API_KEY_ENV = "VIRUSSHARE_API_KEY"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_existing_path(value: str) -> Path | None:
    if not value or value.startswith("<"):
        return None
    try:
        return Path(value).expanduser().resolve(strict=True)
    except OSError:
        return None


def _is_outside_repo(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        path.relative_to(ROOT)
        return False
    except ValueError:
        return path != ROOT


def _free_bytes(path: Path | None) -> int:
    if path is None:
        return 0
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return 0


def _source_auth(source_decision: dict[str, Any], selected_route_override: str | None = None) -> dict[str, Any]:
    summary = source_decision.get("source_status_summary", {})
    selected_route = selected_route_override or str(summary.get("selected_route", "malwarebazaar_primary"))
    if selected_route == "virusshare_fallback":
        env_name = VIRUSSHARE_API_KEY_ENV
        required_for_route = True
    else:
        env_name = MALWAREBAZAAR_AUTH_KEY_ENV
        required_for_route = selected_route == "malwarebazaar_primary"
    value = os.environ.get(env_name, "")
    present = bool(value.strip()) and not value.startswith("<")
    return {
        "selected_route": selected_route,
        "env": env_name,
        "required_for_selected_route": required_for_route,
        "present": present,
        "value_redacted": "present" if present else "absent",
    }


def build_report(
    *,
    report_id: str,
    checklist_path: Path,
    source_decision_path: Path,
    mode: str,
    selected_route: str = "source_decision",
) -> dict[str, Any]:
    checklist_mode = validate_contract(
        checklist_path,
        WAVE1_PRE_EXECUTION_CHECKLIST_SCHEMA,
        validate_wave1_pre_execution_checklist,
    )
    checklist = load_json(checklist_path)
    source_decision = load_json(source_decision_path)
    source_artifact_hashes = {
        "pre_execution_checklist": {
            "path": str(checklist_path),
            "sha256": file_sha256(checklist_path),
        },
        "source_decision": {
            "path": str(source_decision_path),
            "sha256": file_sha256(source_decision_path),
        }
    }
    guard_preconditions = checklist["guard_preconditions"]
    vx_policy = dict(checklist["vx_policy"])
    operator_sequence = [dict(step) for step in checklist["operator_sequence"]]
    checklist_summary = checklist["source_status_summary"]
    guard_to_set = str(guard_preconditions["guard_to_set"])
    required_unset_guard_env = [str(item) for item in guard_preconditions["required_unset_guard_env"]]
    enabled_guard_env = [name for name in required_unset_guard_env if os.environ.get(name)]
    data_root_raw = os.environ.get("TAMANDUA_ML_DATA_ROOT", "")
    data_root_path = _resolve_existing_path(data_root_raw)
    data_root_outside_repo = _is_outside_repo(data_root_path)
    data_root_free_bytes = _free_bytes(data_root_path)
    data_root_capacity_sufficient = data_root_free_bytes >= MIN_GUARDED_EXECUTION_FREE_BYTES
    runtime_operator_sequence = [dict(step) for step in operator_sequence]
    if len(runtime_operator_sequence) > 1 and data_root_raw:
        runtime_required_env = dict(runtime_operator_sequence[1].get("required_env", {}))
        runtime_required_env["TAMANDUA_ML_DATA_ROOT"] = data_root_raw
        runtime_operator_sequence[1]["required_env"] = runtime_required_env
    guarded_execution = mode == "guarded_execution"
    acquisition_guard_enabled = os.environ.get(guard_to_set) == "1"
    prohibited_enabled_guard_env = [name for name in enabled_guard_env if name != guard_to_set]
    vx_guard_env = str(vx_policy["vx_archive_download_guard_env"])
    vx_guard_enabled = bool(os.environ.get(vx_guard_env))
    malware_bazaar_auth_key_present = bool(os.environ.get(MALWAREBAZAAR_AUTH_KEY_ENV))
    selected_route_override = None if selected_route == "source_decision" else selected_route
    source_auth = _source_auth(source_decision, selected_route_override)
    expected_enabled_guard_env = [guard_to_set] if guarded_execution else []
    guard_state_matches_mode = (
        acquisition_guard_enabled and not prohibited_enabled_guard_env
        if guarded_execution
        else not enabled_guard_env
    )

    checks = [
        {
            "name": "pre_execution_checklist_valid",
            "passed": True,
            "detail": f"{checklist_path} ({checklist_mode})",
        },
        {
            "name": "data_root_configured",
            "passed": data_root_path is not None,
            "detail": data_root_raw or "<unset>",
        },
        {
            "name": "data_root_outside_repo",
            "passed": data_root_outside_repo,
            "detail": str(data_root_path) if data_root_path is not None else "<unresolved>",
        },
        {
            "name": "data_root_capacity_sufficient_for_guarded_execution",
            "passed": data_root_capacity_sufficient if guarded_execution else True,
            "detail": json.dumps(
                {
                    "mode": mode,
                    "free_bytes": data_root_free_bytes,
                    "required_free_bytes": MIN_GUARDED_EXECUTION_FREE_BYTES,
                    "enforced": guarded_execution,
                },
                sort_keys=True,
            ),
        },
        {
            "name": "operator_sequence_ready",
            "passed": checklist_summary["operator_sequence_ready"] is True and len(operator_sequence) == 2,
            "detail": json.dumps(
                {
                    "operator_sequence_steps": len(operator_sequence),
                    "checklist_operator_sequence_ready": checklist_summary["operator_sequence_ready"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "goal_snapshot_anchor_preserved_before_guard",
            "passed": checklist_summary["goal_snapshot_anchor_check_passed"] is True,
            "detail": f"checklist.goal_snapshot_anchor_check_passed={checklist_summary['goal_snapshot_anchor_check_passed']}",
        },
        {
            "name": "transcript_contract_missing_before_run",
            "passed": checklist_summary["transcript_contract_missing_before_run"] is True
            and checklist_summary["transcript_contract_validation_before_run"] == "missing"
            and checklist_summary["transcript_contract_valid_before_run"] is False,
            "detail": json.dumps(
                {
                    "transcript_contract_validation_before_run": checklist_summary[
                        "transcript_contract_validation_before_run"
                    ],
                    "transcript_contract_valid_before_run": checklist_summary["transcript_contract_valid_before_run"],
                    "transcript_contract_missing_before_run": checklist_summary["transcript_contract_missing_before_run"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence",
            "passed": checklist_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
            and checklist_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
            and checklist_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
            and checklist_summary["goal_complete"] is False
            and checklist_summary["next_unproven_requirement_id"] == "wave1_governed_acquisition",
            "detail": json.dumps(
                {
                    "wave1_pre_execution_transcript_contract_validation_before_run": checklist_summary[
                        "wave1_pre_execution_transcript_contract_validation_before_run"
                    ],
                    "wave1_pre_execution_transcript_contract_valid_before_run": checklist_summary[
                        "wave1_pre_execution_transcript_contract_valid_before_run"
                    ],
                    "wave1_pre_execution_transcript_contract_missing_before_run": checklist_summary[
                        "wave1_pre_execution_transcript_contract_missing_before_run"
                    ],
                    "wave1_acceptance_intake_transcript_contract_validation": checklist_summary[
                        "wave1_acceptance_intake_transcript_contract_validation"
                    ],
                    "wave1_acceptance_intake_transcript_contract_valid": checklist_summary[
                        "wave1_acceptance_intake_transcript_contract_valid"
                    ],
                    "wave1_transcript_contract_valid_for_manifest_publish": checklist_summary[
                        "wave1_transcript_contract_valid_for_manifest_publish"
                    ],
                    "goal_complete": checklist_summary["goal_complete"],
                    "next_unproven_requirement": checklist_summary["next_unproven_requirement_id"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "guard_state_matches_mode",
            "passed": guard_state_matches_mode,
            "detail": json.dumps(
                {
                    "mode": mode,
                    "guard_to_set": guard_to_set,
                    "enabled_guard_env": enabled_guard_env,
                    "expected_enabled_guard_env": expected_enabled_guard_env,
                    "prohibited_enabled_guard_env": prohibited_enabled_guard_env,
                },
                sort_keys=True,
            ),
        },
        {
            "name": "malware_bazaar_auth_key_present",
            "passed": malware_bazaar_auth_key_present,
            "detail": f"{MALWAREBAZAAR_AUTH_KEY_ENV}=<redacted-present-or-absent>",
        },
        {
            "name": "source_auth_present_for_selected_route",
            "passed": source_auth["present"] is True if source_auth["required_for_selected_route"] else True,
            "detail": json.dumps(
                {
                    "selected_route": source_auth["selected_route"],
                    "env": source_auth["env"],
                    "required_for_selected_route": source_auth["required_for_selected_route"],
                    "present": source_auth["present"],
                    "value_redacted": source_auth["value_redacted"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "vx_archive_download_guard_absent",
            "passed": vx_guard_env in required_unset_guard_env
            and vx_guard_enabled is False
            and vx_policy["vx_download_authorized_by_this_packet"] is False
            and vx_policy["vx_inventory_metadata_only"] is True
            and vx_policy["vx_samples_allowed_in_training_splits"] is False,
            "detail": json.dumps(
                {
                    "vx_archive_download_guard_env": vx_guard_env,
                    "vx_archive_download_guard_enabled": vx_guard_enabled,
                    "vx_download_authorized_by_this_packet": vx_policy["vx_download_authorized_by_this_packet"],
                    "vx_inventory_metadata_only": vx_policy["vx_inventory_metadata_only"],
                    "vx_samples_allowed_in_training_splits": vx_policy["vx_samples_allowed_in_training_splits"],
                },
                sort_keys=True,
            ),
        },
    ]
    ready = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave1-execution-environment-preflight/v1",
        "kind": "MLWave1ExecutionEnvironmentPreflight",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-execution-environment-preflight",
            "claim_boundary": (
                "No-execution Wave 1 environment preflight only. It reads environment variables and local paths, "
                "and does not set guards, acquire samples, publish manifests, train models, run inference, "
                "run benchmarks, or contact live services."
            ),
        },
        "source": {
            "pre_execution_checklist": str(checklist_path),
            "pre_execution_checklist_validation": checklist_mode,
            "source_decision": str(source_decision_path),
            "selected_route_input": selected_route,
            "selected_route_effective": source_auth["selected_route"],
        },
        "source_artifact_hashes": source_artifact_hashes,
        "mode": mode,
        "ready": ready,
        "data_root": {
            "env": "TAMANDUA_ML_DATA_ROOT",
            "configured": data_root_path is not None,
            "raw": data_root_raw,
            "resolved": str(data_root_path) if data_root_path is not None else "",
            "outside_repo": data_root_outside_repo,
            "free_bytes": data_root_free_bytes,
            "required_free_bytes_for_guarded_execution": MIN_GUARDED_EXECUTION_FREE_BYTES,
            "capacity_sufficient_for_guarded_execution": data_root_capacity_sufficient,
        },
        "operator_sequence": operator_sequence,
        "runtime_operator_sequence": runtime_operator_sequence,
        "vx_policy": vx_policy,
        "guard_policy": {
            "guard_to_set": guard_to_set,
            "required_unset_guard_env": required_unset_guard_env,
            "enabled_guard_env": enabled_guard_env,
            "expected_enabled_guard_env": expected_enabled_guard_env,
            "prohibited_enabled_guard_env": prohibited_enabled_guard_env,
            "acquisition_guard_enabled": acquisition_guard_enabled,
            "vx_archive_download_guard_env": vx_guard_env,
            "vx_archive_download_guard_enabled": vx_guard_enabled,
            "guard_state_matches_mode": guard_state_matches_mode,
        },
        "malware_bazaar_auth": {
            "env": MALWAREBAZAAR_AUTH_KEY_ENV,
            "present": malware_bazaar_auth_key_present,
            "value_redacted": "present" if malware_bazaar_auth_key_present else "absent",
        },
        "source_auth": source_auth,
        "source_status_summary": {
            "ready": ready,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "data_root_configured": data_root_path is not None,
            "data_root_outside_repo": data_root_outside_repo,
            "data_root_free_bytes": data_root_free_bytes,
            "data_root_required_free_bytes_for_guarded_execution": MIN_GUARDED_EXECUTION_FREE_BYTES,
            "data_root_capacity_sufficient_for_guarded_execution": data_root_capacity_sufficient,
            "operator_sequence_steps": len(operator_sequence),
            "operator_sequence_ready": checklist_summary["operator_sequence_ready"] is True and len(operator_sequence) == 2,
            "goal_snapshot_anchor_check_passed": checklist_summary["goal_snapshot_anchor_check_passed"] is True,
            "transcript_contract_validation_before_run": checklist_summary["transcript_contract_validation_before_run"],
            "transcript_contract_valid_before_run": bool(checklist_summary["transcript_contract_valid_before_run"]),
            "transcript_contract_missing_before_run": checklist_summary["transcript_contract_missing_before_run"] is True,
            "wave1_pre_execution_transcript_contract_validation_before_run": checklist_summary[
                "wave1_pre_execution_transcript_contract_validation_before_run"
            ],
            "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                checklist_summary["wave1_pre_execution_transcript_contract_valid_before_run"]
            ),
            "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                checklist_summary["wave1_pre_execution_transcript_contract_missing_before_run"]
            ),
            "wave1_acceptance_intake_transcript_contract_validation": checklist_summary[
                "wave1_acceptance_intake_transcript_contract_validation"
            ],
            "wave1_acceptance_intake_transcript_contract_valid": bool(
                checklist_summary["wave1_acceptance_intake_transcript_contract_valid"]
            ),
            "wave1_transcript_contract_valid_for_manifest_publish": bool(
                checklist_summary["wave1_transcript_contract_valid_for_manifest_publish"]
            ),
            "guard_state_matches_mode": guard_state_matches_mode,
            "malware_bazaar_auth_key_env": MALWAREBAZAAR_AUTH_KEY_ENV,
            "malware_bazaar_auth_key_present": malware_bazaar_auth_key_present,
            "source_selected_route": source_auth["selected_route"],
            "source_auth_env": source_auth["env"],
            "source_auth_required_for_selected_route": source_auth["required_for_selected_route"],
            "source_auth_present": source_auth["present"],
            "vx_archive_download_guard_absent": vx_guard_enabled is False,
            "vx_download_authorized_by_preflight": False,
            "vx_inventory_metadata_only": vx_policy["vx_inventory_metadata_only"],
            "vx_samples_allowed_in_training_splits": vx_policy["vx_samples_allowed_in_training_splits"],
            "mode": mode,
            "goal_complete": bool(checklist_summary["goal_complete"]),
            "completion_state": str(checklist_summary["completion_state"]),
            "goal_missing_requirements": int(checklist_summary["goal_missing_requirements"]),
            "goal_required_evidence_total": int(checklist_summary["goal_required_evidence_total"]),
            "goal_present_required_evidence": int(checklist_summary["goal_present_required_evidence"]),
            "goal_usable_required_evidence": int(checklist_summary["goal_usable_required_evidence"]),
            "goal_missing_required_evidence": int(checklist_summary["goal_missing_required_evidence"]),
            "goal_unusable_present_required_evidence": int(checklist_summary["goal_unusable_present_required_evidence"]),
            "next_unproven_requirement_id": str(checklist_summary["next_unproven_requirement_id"]),
            "next_unproven_requirement_phase": str(checklist_summary["next_unproven_requirement_phase"]),
            "next_unproven_execute_guard_env": str(checklist_summary["next_unproven_execute_guard_env"]),
            "missing_requirement_ids": checklist_summary["missing_requirement_ids"],
            "evidence_status_summary": checklist_summary["evidence_status_summary"],
            "next_unproven_requirement": checklist_summary["next_unproven_requirement"],
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    def render_required_env(required_env: dict[str, Any]) -> str:
        if not required_env:
            return "none"
        return ", ".join(f"{name}={value}" for name, value in sorted(required_env.items()))

    lines = [
        "# ML Wave 1 Execution Environment Preflight",
        "",
        f"Ready: `{report['ready']}`",
        f"Mode: `{report['mode']}`",
        f"Data root outside repo: `{report['data_root']['outside_repo']}`",
        f"Data root free GiB: `{report['data_root']['free_bytes'] / (1024 ** 3):.2f}`",
        f"Data root capacity sufficient for guarded execution: `{report['data_root']['capacity_sufficient_for_guarded_execution']}`",
        f"Operator sequence ready: `{report['source_status_summary']['operator_sequence_ready']}`",
        f"Enabled guards: `{len(report['guard_policy']['enabled_guard_env'])}`",
        f"MalwareBazaar Auth-Key present: `{report['malware_bazaar_auth']['present']}`",
        f"Selected source route: `{report['source_auth']['selected_route']}`",
        f"Selected source auth env: `{report['source_auth']['env']}`",
        f"Selected source auth present: `{report['source_auth']['present']}`",
        f"VX guard absent: `{report['source_status_summary']['vx_archive_download_guard_absent']}`",
        "",
        "## Source Fingerprints",
        "",
    ]
    for name, source_hash in report["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: `{source_hash['sha256']}` (`{source_hash['path']}`)")
    lines.extend(
        [
            "",
        "## Operator Sequence",
        "",
        ]
    )
    for step in report["operator_sequence"]:
        lines.append(f"- Step `{step['step']}` `{step['mode']}`: `{step['command']}`")
    lines.extend(
        [
            "",
            "## Runtime Operator Sequence",
            "",
        ]
    )
    for step in report["runtime_operator_sequence"]:
        required_env = render_required_env(step.get("required_env", {}))
        lines.append(
            f"- Step `{step['step']}` `{step['mode']}`: `{step['command']}`; required env: `{required_env}`"
        )
    lines.extend(
        [
            "",
            "## Checks",
            "",
        ]
    )
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-execution-checklist", type=Path, default=DEFAULT_CHECKLIST)
    parser.add_argument("--source-decision", type=Path, default=DEFAULT_SOURCE_DECISION)
    parser.add_argument("--mode", choices=["pre_authorization", "guarded_execution"], default="pre_authorization")
    parser.add_argument(
        "--selected-route",
        choices=["source_decision", "malwarebazaar_primary", "virusshare_fallback"],
        default="source_decision",
        help="Use the source-decision route by default, or an explicit governed route override.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260604T_ml_wave1_execution_environment_preflight")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            checklist_path=args.pre_execution_checklist,
            source_decision_path=args.source_decision,
            mode=args.mode,
            selected_route=args.selected_route,
        )
    except ContractError as exc:
        print(f"ml_wave1_execution_environment_preflight=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "ready" if report["ready"] else "blocked"
    print(f"ml_wave1_execution_environment_preflight={status} json={args.output}")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
