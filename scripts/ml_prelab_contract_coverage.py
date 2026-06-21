#!/usr/bin/env python3
"""
Report ML pre-lab contract coverage against validate_ml_contracts.py arguments.

This is a no-execution coverage report. It parses the validator CLI and the
pre-lab launcher text, then records which contracts are validated by pre-lab,
which are intentional exclusions, and which would be unexpected gaps.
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
DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_VALIDATOR = ROOT / "tools/detection_validation/validate_ml_contracts.py"
DEFAULT_PRELAB = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff/ml_prelab_validation_launcher.ps1"
CANONICAL_NEXT_ACTION_RECEIPT = "20260604T-ml-prelab-next-action-validation.run.json"
HISTORICAL_NEXT_ACTION_PATTERN = "*-ml-next-action-validation-only.run.json"
ACTIVE_NEXT_ACTION_REFERENCE_FILES = [
    DEFAULT_RUNS / "20260604T-ml-execution-master-handoff.json",
    DEFAULT_RUNS / "20260604T-ml-next-gate-authorization-packet.json",
    DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.json",
    DEFAULT_RUNS / "20260604T-ml-wave1-guarded-run-command-packet.json",
    DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff/ml_prelab_validation_launcher.ps1",
    DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff/wave_1_real_acquisition_launcher.ps1",
    ROOT / "schemas/ml_execution_master_handoff_v1.schema.json",
    ROOT / "schemas/ml_next_gate_authorization_packet_v1.schema.json",
    ROOT / "schemas/ml_wave1_operator_launch_brief_v1.schema.json",
    ROOT / "schemas/ml_wave1_guarded_run_command_packet_v1.schema.json",
]


INTENTIONAL_EXCLUSIONS = {
    "--dataset-manifest": "validator default smoke dataset is always validated without an explicit pre-lab argument",
    "--benchmark-report": "validator default smoke benchmark report is always validated without an explicit pre-lab argument",
    "--model-contract": "validator default model contract example is always validated without an explicit pre-lab argument",
    "--wave1-acquisition-transcript": "real acquisition transcript is intentionally absent before guarded Wave 1 acquisition",
}

REQUIRED_VALIDATOR_INVARIANT_TERMS = [
    "operator_sequence_modes_sha256",
    "operator_commands_by_mode_sha256",
    "operator_sequence_steps",
    "operator_sequence_ready",
    "execution_packet_operator_sequence",
    "execution_packet_operator_sequence_modes",
    "execution_packet_operator_sequence_step_count",
    "execution_packet_operator_sequence_preserved",
    "guard_set_command",
    "guard_cleanup_command",
    "required_transcript_fields_sha256",
    "authorized_acquisition",
    "acquisition_command_sha256",
    "stdout_sha256",
    "stderr_sha256",
    "published_logs_are_sanitized",
    "hashes_cover_published_sanitized_logs",
    "sanitization_rules_sha256",
    "required_fields_sha256",
    "template_fields_sha256",
    "hash_mismatch_count",
    "packet_consistency_hash_mismatch_count",
    "packet_operator_hashes_match_sources",
    "packet_operator_hash_mismatch",
    "authorized_acquisition_mismatch_count",
    "packet_authorized_acquisition_mismatch",
    "publish_command_sha256",
    "metadata_sha256_required",
    "metadata_sha256",
    "metadata_size_bytes",
    "safe_command_fingerprints",
    "claim_safe_command_fingerprints",
    "handoff_safe_command_fingerprints",
    "benchmark_handoff_command_fingerprints",
    "critical_path_validation_command_sha256",
    "benchmark_unblock_validation_command_sha256",
    "unblock_validation_command_sha256",
    "orphan_handoff_files",
    "status_preserves_handoff_coverage",
    "safety_assertions",
    "command_validation_only",
    "execute_guard_absent",
    "no_real_operation_evidence",
    "guarded_command_printed",
    "guarded_would_run_command_printed",
    "data_root_outside_repo",
    "items_without_command_exposure",
    "queue_items_blocked_without_command_exposure",
    "handoffs_preserve_blocked_no_command_counts",
    "status_preserves_blocked_no_command_counts",
    "validation_commands_preserved",
    "validation_only_command_count",
    "guarded_execute_command_count",
    "guarded_required_env_count",
    "command_guard_boundary_preserved",
    "inventory_role",
    "used_in_training",
    "raw_archives_in_repo",
    "archive_extraction_performed",
    "endpoint_exposed",
    "required_unset_guard_env",
    "ml_execution_guards_unset",
    "ml_lab_standby_guards_unset",
    "ml_lab_standby_required_unset_guard_env",
    "ml_lab_standby_enabled_guards",
    "packet_lab_standby_guard_proof_matches_operator_brief",
    "lab_standby_guard_proof_mismatch_count",
    "wave1_packet_consistency_lab_standby_guard_proof_mismatch_count",
    "wave1_packet_consistency_ml_lab_standby_guards_unset",
    "ml_execution_master_handoff_lab_guard_proof_mismatch_count",
    "ml_execution_master_handoff_ml_lab_standby_guards_unset",
    "wave1_operator_path_steps",
    "wave1_operator_path_step_count",
    "wave1_operator_publish_guard_env",
    "operator_subsequence",
    "usable",
    "evidence_usable_for_goal",
    "completion_state",
    "completion_summary",
    "completion_requirements",
    "goal_ready",
    "MLGoalSnapshot",
    "ready_for_completion_claim",
    "mismatched_snapshot_fields",
    "shared_snapshot_matches_master",
    "platform_completion_summary",
    "platform_requirement_ids",
    "platform_requirement_ids_match",
    "platform_status",
    "platform_blockers",
    "missing_requirement_ids",
    "missing_required_evidence_refs",
    "missing_required_evidence_by_requirement",
    "next_gate_validation_command",
    "next_gate_execute_command",
    "next_gate_execute_guard_env",
    "authorization_inputs_sha256",
    "authorized_for_guarded_execution",
    "validation_command_no_execute",
    "publish_command_has_execute",
    "execute_command_has_execute",
    "lab_guards_unset",
    "ready_to_set_real_acquisition_guard",
    "transcript_absent_before_run",
    "production_manifest_absent_before_run",
    "post_acquisition_not_started",
    "lab_guards_unset_before_run",
    "wave1_pre_execution_checklist",
    "current_source_artifacts",
    "guard_preconditions",
    "wave1_execution_environment_preflight",
    "data_root_configured",
    "guard_state_matches_mode",
    "env:TAMANDUA_ML_DATA_ROOT_exists",
    "env:TAMANDUA_ML_DATA_ROOT_writable",
    "env:TAMANDUA_ML_DATA_ROOT_free_space_gb",
    "$dataRootFreeSpaceGb -ge 50",
    "env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD_unset",
    "env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION_ready_for_execute",
    "expected_enabled_guard_env",
    "prohibited_enabled_guard_env",
    "wave1_validation_only_guard_drift_probe",
    "guard_drift_rejected",
    "real_acquisition_not_started",
    "would_run_command_not_printed",
    "wave1_guarded_extra_guard_drift_probe",
    "extra_guard_drift_rejected",
    "preflight_reported_blocked",
    "wave1_operator_go_no_go_summary",
    "ready_for_operator_go_no_go",
    "operator_decision",
    "enabled_guards_before_authorization",
    "no_execution_claim_boundary",
    "wave1_post_acquisition_go_no_go_summary",
    "ready_for_manifest_publish_go_no_go",
    "go_for_guarded_manifest_publish",
    "publish_guard_env",
    "manifest_not_already_published",
    "canonical_manifest_raw_samples_not_in_git",
    "canonical_manifest_raw_sample_storage_external",
    "canonical_manifest_storage_refs_match_expected_layout",
    "canonical_dataset_manifest_sha256_matches_publish_receipt",
    "TAMANDUA_ALLOW_ML_TRAINING",
    "inline training guard assignment",
    "wave2_ml1_operator_go_no_go_summary",
    "ready_for_ml1_candidate_go_no_go",
    "go_for_guarded_ml1_candidate",
    "execute_guard_env",
    "local_training_environment_ready",
    "wave2_ml2_ml3_operator_go_no_go_summary",
    "ready_for_ml2_ml3_parity_go_no_go",
    "go_for_guarded_ml2_ml3_parity",
    "TAMANDUA_ALLOW_ML_PARITY",
    "inline parity guard assignment",
    "ml3_agent_parity_report.py",
    "ml_agent_onnx_parity",
    "ml-prod-candidate-v1-ml3-agent-parity-results.json",
    "ml-prod-candidate-v1-ml3-agent-parity.json",
    "ML-3 agent parity report is not pass",
    "ML3_AGENT_PRODUCTION_GAP_AUDIT_SCHEMA",
    "ML3_AGENT_PRODUCTION_GAP_AUDIT_API_VERSION",
    "validate_ml3_agent_production_gap_audit",
    "--ml3-agent-production-gap-audit",
    "missing_canonical_ml3_agent_parity_report",
    "canonical_ml3_agent_parity_ready",
    "unblocks_ml5_platform_replay",
    "rustc_minimum_version",
    "rustc_meets_minimum_for_agent_onnx_parity",
    "rustc_below_minimum_for_agent_onnx_parity",
    "agent_onnx_toolchain_ready",
    "ml1_candidate_artifacts_ready",
    "agent_parity_inputs_ready",
    "parity_lab_environment_ready",
    "wave2_ml4_operator_go_no_go_summary",
    "ready_for_ml4_service_benchmark_go_no_go",
    "go_for_guarded_ml4_service_benchmark",
    "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
    "inline service benchmark guard assignment",
    "ml-prod-candidate-v1-ml4-api.json",
    "ML-4 service benchmark report validation failed",
    "required_secret_env",
    "ml1_candidate_report_ready",
    "service_benchmark_inputs_ready",
    "service_auth_ready",
    "service_lab_environment_ready",
    "wave3_ml5_operator_go_no_go_summary",
    "ready_for_ml5_pipeline_replay_go_no_go",
    "go_for_guarded_ml5_pipeline_replay",
    "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
    "inline pipeline replay guard assignment",
    "ml-prod-candidate-v1-ml5-pipeline.json",
    "ML-5 pipeline benchmark report validation failed",
    "upstream_benchmark_lanes_ready",
    "pipeline_replay_inputs_ready",
    "pipeline_lab_environment_ready",
    "wave3_ml6_operator_go_no_go_summary",
    "ready_for_ml6_holdout_go_no_go",
    "go_for_guarded_ml6_holdout",
    "TAMANDUA_ALLOW_ML_HOLDOUT",
    "inline holdout guard assignment",
    "ml-prod-candidate-v1-ml6-holdout.json",
    "ML-6 holdout benchmark report validation failed",
    "required_cutoff_env",
    "ml1_candidate_ready_for_holdout",
    "holdout_cutoff_ready",
    "holdout_inputs_ready",
    "holdout_lab_environment_ready",
    "ML_VIRUSSHARE_FALLBACK_READINESS_SCHEMA",
    "ML_VIRUSSHARE_FALLBACK_COMMAND_PACKET_CHECK_SCHEMA",
    "ML_VIRUSSHARE_FALLBACK_TRANSITION_AUDIT_SCHEMA",
    "ML_VIRUSSHARE_FALLBACK_READINESS_API_VERSION",
    "ML_VIRUSSHARE_FALLBACK_COMMAND_PACKET_CHECK_API_VERSION",
    "ML_VIRUSSHARE_FALLBACK_TRANSITION_AUDIT_API_VERSION",
    "validate_ml_virusshare_fallback_readiness",
    "validate_ml_virusshare_fallback_command_packet_check",
    "validate_ml_virusshare_fallback_transition_audit",
    "--ml-virusshare-fallback-readiness",
    "--ml-virusshare-fallback-command-packet-check",
    "--ml-virusshare-fallback-transition-audit",
    "ready_for_guarded_virusshare_fallback",
    "ready_for_secret_gated_fallback_execution",
    "ready_for_manifest_publish_after_fallback",
    "virusshare_api_key_not_placeholder",
    "required_artifacts.onnx_model.path",
    "ml-prod-candidate-v1-artifacts/malware_smell.onnx",
    "candidate_ml2_report",
    "validation_only_not_evidence",
    "blocked_artifact",
    "metadata_only",
    "coordination_only",
    "claim_evidence_usability_match",
    "lane_evidence_usable_for_goal",
    "current_evidence_usable_for_goal",
    "lane_evidence_usability_match",
    "evidence_item_count",
    "handoff_evidence_items_match_critical_path",
    "evidence_mismatches",
    "critical_path_evidence_item_count",
    "critical_path_evidence_usable_for_goal",
    "handoff_evidence_usable_for_goal",
    "resolution_contract",
    "required_resolution_fragments_by_package",
    "resolution_plan",
    "resolution_plan_count",
    "resolution_command_available_count",
    "steps_with_resolution_command",
    "contract_dry_run",
    "fixture_only",
    "template_only",
    "PLACEHOLDER_RE",
    "pipeline_trace_ref",
    "agent_parity_report_ref",
    "ml_service_report_ref",
    "non-placeholder evidence reference",
    "placeholders are forbidden",
    "candidate_required_artifact",
    "production_evidence",
    "invalid_content",
    "smoke_artifact",
    "empty_dataset",
    "wrong_lane",
    "quality_gate_not_pass",
    "wave2_ml1_lab_guard_proof_mismatch_count",
    "wave2_ml1_ml_lab_standby_guards_unset",
    "wave2_ml2_ml3_lab_guard_proof_mismatch_count",
    "wave2_ml2_ml3_ml_lab_standby_guards_unset",
    "wave2_ml4_lab_guard_proof_mismatch_count",
    "wave2_ml4_ml_lab_standby_guards_unset",
]


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def validator_args(path: Path) -> set[str]:
    args: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        marker = 'parser.add_argument("'
        if marker not in line:
            continue
        rest = line.split(marker, 1)[1]
        arg = rest.split('"', 1)[0]
        if arg.startswith("--"):
            args.add(arg)
    return args


def prelab_args(path: Path) -> set[str]:
    args: set[str] = set()
    for token in path.read_text(encoding="utf-8").replace("`", " ").split():
        if token.startswith("--"):
            args.add(token.strip())
    return args


def next_action_receipt_audit(runs_dir: Path) -> dict[str, Any]:
    canonical_path = runs_dir / CANONICAL_NEXT_ACTION_RECEIPT
    historical_paths = sorted(runs_dir.glob(HISTORICAL_NEXT_ACTION_PATTERN))
    historical_names = [path.name for path in historical_paths]
    active_refs_to_canonical: list[str] = []
    active_refs_to_historical: list[str] = []
    checked_files: list[str] = []

    for path in ACTIVE_NEXT_ACTION_REFERENCE_FILES:
        if not path.exists():
            continue
        checked_files.append(display_path(path))
        text = path.read_text(encoding="utf-8", errors="ignore")
        if CANONICAL_NEXT_ACTION_RECEIPT in text:
            active_refs_to_canonical.append(display_path(path))
        for name in historical_names:
            if name in text:
                active_refs_to_historical.append(f"{display_path(path)}::{name}")

    passed = canonical_path.exists() and bool(active_refs_to_canonical) and not active_refs_to_historical
    return {
        "canonical_receipt": display_path(canonical_path),
        "canonical_receipt_exists": canonical_path.exists(),
        "historical_receipt_pattern": HISTORICAL_NEXT_ACTION_PATTERN,
        "historical_receipt_count": len(historical_paths),
        "historical_receipts": historical_names,
        "active_reference_files_checked": len(checked_files),
        "active_reference_file_names": checked_files,
        "active_refs_to_canonical_receipt": len(active_refs_to_canonical),
        "active_ref_files_to_canonical_receipt": active_refs_to_canonical,
        "active_refs_to_historical_receipts": len(active_refs_to_historical),
        "active_ref_files_to_historical_receipts": active_refs_to_historical,
        "passed": passed,
    }


def build_report(*, report_id: str, validator_path: Path, prelab_path: Path) -> dict[str, Any]:
    declared = validator_args(validator_path)
    covered = prelab_args(prelab_path)
    validator_text = validator_path.read_text(encoding="utf-8")
    missing_invariant_terms = [
        term for term in REQUIRED_VALIDATOR_INVARIANT_TERMS if term not in validator_text
    ]
    covered_validator_args = covered.intersection(declared)
    arguments: list[dict[str, str]] = []
    for arg in sorted(declared):
        if arg in covered:
            arguments.append({"argument": arg, "status": "covered", "reason": "explicitly passed to pre-lab contract sweep"})
        elif arg in INTENTIONAL_EXCLUSIONS:
            arguments.append({"argument": arg, "status": "intentional_exclusion", "reason": INTENTIONAL_EXCLUSIONS[arg]})
        else:
            arguments.append({"argument": arg, "status": "unexpected_missing", "reason": "validator argument is not covered by pre-lab"})

    unexpected_missing = [item["argument"] for item in arguments if item["status"] == "unexpected_missing"]
    covered_args = [item["argument"] for item in arguments if item["status"] == "covered"]
    intentional_exclusion_args = [item["argument"] for item in arguments if item["status"] == "intentional_exclusion"]
    receipt_audit = next_action_receipt_audit(DEFAULT_RUNS)
    complete = not unexpected_missing and not missing_invariant_terms and receipt_audit["passed"]
    return {
        "api_version": "tamandua.io/ml-prelab-contract-coverage/v1",
        "kind": "MLPrelabContractCoverage",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-prelab-contract-coverage",
            "claim_boundary": (
                "No-execution ML pre-lab contract coverage report only. It parses local scripts "
                "and does not run launchers, acquire samples, publish manifests, train models, "
                "run inference, benchmarks, or live services."
            ),
        },
        "source": {
            "validator": display_path(validator_path),
            "prelab_launcher": display_path(prelab_path),
            "source_contract_argument_summary": {
                "validator_args": len(declared),
                "validator_arg_names": sorted(declared),
                "prelab_args": len(covered_validator_args),
                "prelab_arg_names": sorted(covered_validator_args),
                "intentional_exclusion_args": len(INTENTIONAL_EXCLUSIONS),
                "intentional_exclusion_arg_names": sorted(INTENTIONAL_EXCLUSIONS),
            },
            "source_validator_invariant_summary": {
                "required_invariant_terms": len(REQUIRED_VALIDATOR_INVARIANT_TERMS),
                "required_invariant_term_names": list(REQUIRED_VALIDATOR_INVARIANT_TERMS),
                "covered_invariant_terms": len(REQUIRED_VALIDATOR_INVARIANT_TERMS) - len(missing_invariant_terms),
                "covered_invariant_term_names": [
                    term for term in REQUIRED_VALIDATOR_INVARIANT_TERMS if term not in missing_invariant_terms
                ],
                "missing_invariant_terms": len(missing_invariant_terms),
                "missing_invariant_term_names": list(missing_invariant_terms),
            },
            "source_next_action_receipt_summary": receipt_audit,
            "source_status_summary": {
                "complete": complete,
                "argument_count": len(arguments),
                "covered_args": len(covered_args),
                "covered_arg_names": sorted(covered_args),
                "intentional_exclusions": len(intentional_exclusion_args),
                "intentional_exclusion_arg_names": sorted(intentional_exclusion_args),
                "unexpected_missing": len(unexpected_missing),
                "unexpected_missing_arg_names": sorted(unexpected_missing),
                "required_invariant_terms": len(REQUIRED_VALIDATOR_INVARIANT_TERMS),
                "missing_invariant_terms": len(missing_invariant_terms),
                "missing_invariant_term_names": list(missing_invariant_terms),
                "next_action_receipt_audit_passed": receipt_audit["passed"],
                "active_refs_to_canonical_next_action_receipt": receipt_audit["active_refs_to_canonical_receipt"],
                "active_refs_to_historical_next_action_receipts": receipt_audit["active_refs_to_historical_receipts"],
            },
        },
        "complete": complete,
        "unexpected_missing": unexpected_missing,
        "missing_validator_invariants": missing_invariant_terms,
        "summary": {
            "validator_args": len(declared),
            "covered_args": sum(1 for item in arguments if item["status"] == "covered"),
            "intentional_exclusions": sum(1 for item in arguments if item["status"] == "intentional_exclusion"),
            "allowed_intentional_exclusions": sorted(INTENTIONAL_EXCLUSIONS),
            "unexpected_missing": len(unexpected_missing),
            "required_invariant_terms": len(REQUIRED_VALIDATOR_INVARIANT_TERMS),
            "missing_validator_invariants": len(missing_invariant_terms),
            "next_action_receipt_audit_passed": receipt_audit["passed"],
            "active_refs_to_canonical_next_action_receipt": receipt_audit["active_refs_to_canonical_receipt"],
            "active_refs_to_historical_next_action_receipts": receipt_audit["active_refs_to_historical_receipts"],
            "historical_next_action_receipts": receipt_audit["historical_receipts"],
        },
        "arguments": arguments,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Pre-lab Contract Coverage",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Complete: `{report['complete']}`",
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
    lines.extend(["", "## Arguments", ""])
    for item in report["arguments"]:
        lines.append(f"- `{item['argument']}` status=`{item['status']}` - {item['reason']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validator", type=Path, default=DEFAULT_VALIDATOR)
    parser.add_argument("--prelab-launcher", type=Path, default=DEFAULT_PRELAB)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-prelab-contract-coverage.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-prelab-contract-coverage.md")
    parser.add_argument("--report-id", default="20260604T_ml_prelab_contract_coverage")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(report_id=args.report_id, validator_path=args.validator, prelab_path=args.prelab_launcher)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_prelab_contract_coverage={'pass' if report['complete'] else 'fail'} json={args.output}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
