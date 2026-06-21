#!/usr/bin/env python3
"""
Emit current no-execution status for the Tamandua ML execution plan.

This script does not download datasets, train models, run inference, or contact
live services. It summarizes whether each ML wave can be launched from the
current repository/env state and records the remaining blockers as evidence.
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
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ml_execution_plan import build_plan  # noqa: E402


PLACEHOLDERS = {
    "TAMANDUA_ML_DATA_ROOT": "<external-isolated-malware-lab-data-root>",
    "TAMANDUA_ML_API_KEY": "<ml-service-api-key>",
    "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>",
    "VIRUSSHARE_API_KEY": "<virusshare-api-key>",
}

WAVE_REQUIRED_LAUNCHERS = {
    1: [
        "wave_1_real_acquisition_launcher.ps1",
        "wave_1_virusshare_fallback_acquisition_launcher.ps1",
        "wave_1_virusshare_fallback_readiness_launcher.ps1",
    ],
    2: [
        "wave_2_ml1_candidate_launcher.ps1",
        "wave_2_ml2_ml3_parity_launcher.ps1",
        "wave_2_ml4_service_launcher.ps1",
    ],
    3: [
        "wave_3_ml5_pipeline_launcher.ps1",
        "wave_3_ml6_holdout_launcher.ps1",
    ],
}

PACKAGE_LAUNCHERS = {
    "ml_data_governed_acquisition": "wave_1_real_acquisition_launcher.ps1",
    "ml1_train_candidate_and_model_card": "wave_2_ml1_candidate_launcher.ps1",
    "ml2_ml3_onnx_agent_parity": "wave_2_ml2_ml3_parity_launcher.ps1",
    "ml4_live_service_benchmark": "wave_2_ml4_service_launcher.ps1",
    "ml5_full_pipeline_replay": "wave_3_ml5_pipeline_launcher.ps1",
    "ml6_cross_time_holdout": "wave_3_ml6_holdout_launcher.ps1",
}

PACKAGE_EXECUTION_GUARDS = {
    "ml_data_governed_acquisition": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "ml1_train_candidate_and_model_card": "TAMANDUA_ALLOW_ML_TRAINING",
    "ml2_ml3_onnx_agent_parity": "TAMANDUA_ALLOW_ML_PARITY",
    "ml4_live_service_benchmark": "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
    "ml5_full_pipeline_replay": "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
    "ml6_cross_time_holdout": "TAMANDUA_ALLOW_ML_HOLDOUT",
}

DATASET_MANIFEST_ARTIFACT = "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"
ACQUISITION_RECEIPT_ARTIFACT = "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json"
MANIFEST_PUBLISH_GUARD = "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
VIRUSSHARE_SOURCE_DECISION_API_VERSION = "tamandua.io/ml-wave1-source-decision/v1"


def evidence_state_from_status(status: str) -> str:
    if status == "ready":
        return "ready_validation_only"
    return status


def repo_relative_exists(path: str) -> bool:
    return (ROOT / path).exists()


def env_state(name: str, environ: dict[str, str]) -> dict[str, Any]:
    value = environ.get(name, "")
    placeholder = PLACEHOLDERS.get(name)
    present = bool(value.strip()) and value != placeholder
    result: dict[str, Any] = {
        "name": name,
        "present": present,
        "placeholder": bool(value and value == placeholder),
        "value_redacted": "present" if present else "missing_or_placeholder",
    }
    if name == "TAMANDUA_ML_DATA_ROOT":
        outside_repo = False
        if present:
            resolved_data_root = Path(value).expanduser().resolve()
            resolved_repo = ROOT.resolve()
            try:
                resolved_data_root.relative_to(resolved_repo)
                outside_repo = False
            except ValueError:
                outside_repo = True
        result["outside_repo"] = outside_repo
    return result


def handoff_state(handoff_dir: Path, wave: int) -> dict[str, Any]:
    handoff = handoff_dir / f"wave_{wave}_handoff.md"
    preflight = handoff_dir / f"wave_{wave}_preflight.ps1"
    launchers = [
        {
            "name": launcher,
            "path": str(handoff_dir / launcher),
            "exists": (handoff_dir / launcher).exists(),
        }
        for launcher in WAVE_REQUIRED_LAUNCHERS.get(wave, [])
    ]
    return {
        "wave": wave,
        "handoff_path": str(handoff),
        "handoff_exists": handoff.exists(),
        "preflight_path": str(preflight),
        "preflight_exists": preflight.exists(),
        "required_launchers": launchers,
    }


def global_launcher_state(handoff_dir: Path) -> list[dict[str, Any]]:
    launchers = [
        (
            "ml_readiness_refresh_launcher.ps1",
            "No-execution refresh only. Does not acquire samples, train models, run inference, benchmarks, or live services.",
        ),
        (
            "ml_benchmark_refresh_launcher.ps1",
            "No-execution benchmark refresh only. Does not acquire samples, publish manifests, train models, run inference, benchmarks, or live services.",
        ),
        (
            "ml_prelab_validation_launcher.ps1",
            "No-execution pre-lab validation only. Does not acquire samples, publish manifests, train models, run inference, benchmarks, or live services.",
        ),
    ]
    return [
        {
            "name": launcher,
            "path": str(handoff_dir / launcher),
            "exists": (handoff_dir / launcher).exists(),
            "claim_boundary": claim_boundary,
        }
        for launcher, claim_boundary in launchers
    ]


def package_blockers(package: dict[str, Any], packages_by_id: dict[str, dict[str, Any]], environ: dict[str, str]) -> list[str]:
    blockers: list[str] = []
    if package["status"] == "evidence_exists":
        return blockers
    for dependency_id in package["dependencies"]:
        dependency = packages_by_id[dependency_id]
        if dependency["status"] != "evidence_exists":
            blockers.append(f"dependency_not_evidence:{dependency_id}:{dependency['status']}")
    for name in package["required_env"]:
        state = env_state(name, environ)
        if not state["present"]:
            blockers.append(f"missing_env:{name}")
        if name == "TAMANDUA_ML_DATA_ROOT" and not state.get("outside_repo", False):
            blockers.append("unsafe_env:TAMANDUA_ML_DATA_ROOT_not_outside_repo")
    for artifact in package["required_artifacts"]:
        if not repo_relative_exists(artifact):
            blockers.append(f"missing_required_artifact:{artifact}")
    return blockers


def launcher_command(path: str, *, execute: bool = False) -> str:
    suffix = " -Execute" if execute else ""
    if Path(path).is_absolute():
        return f"& '{path}'{suffix}"
    return f".\\{path}{suffix}"


def production_manifest_path(environ: dict[str, str]) -> Path | None:
    data_root = environ.get("TAMANDUA_ML_DATA_ROOT", "")
    state = env_state("TAMANDUA_ML_DATA_ROOT", environ)
    if not state["present"] or not state.get("outside_repo", False):
        return None
    return Path(data_root).expanduser().resolve() / "production" / "manifest.json"


def publish_dataset_manifest_command(handoff_dir: Path) -> str:
    return launcher_command(str(handoff_dir / "wave_1_manifest_publish_launcher.ps1"), execute=True)


def post_acquisition_refresh_command(handoff_dir: Path) -> str:
    return launcher_command(str(handoff_dir / "wave_1_post_acquisition_refresh_launcher.ps1"), execute=False)


def publish_dataset_manifest_validation_command(production_manifest: Path, handoff_dir: Path) -> str:
    command = launcher_command(str(handoff_dir / "wave_1_manifest_publish_launcher.ps1"), execute=False)
    escaped_manifest = str(production_manifest).replace("'", "''")
    escaped_command = command.replace("'", "''")
    return (
        f"if (-not (Test-Path '{escaped_manifest}')) {{ throw 'Missing external production manifest: {escaped_manifest}' }}; "
        "Write-Host 'Validation-only mode. Sanitized dataset manifest was not published.'; "
        "Write-Host 'Guard set command for the isolated publish shell:'; "
        "Write-Host '$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = ''1'''; "
        "Write-Host 'Guard cleanup command after the run:'; "
        "Write-Host 'Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue'; "
        "Write-Host 'Command that would run after -Execute with the guard set:'; "
        f"Write-Host '{escaped_command}'"
    )


def load_source_decision(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("api_version") != VIRUSSHARE_SOURCE_DECISION_API_VERSION:
        return None
    if data.get("kind") != "MLWave1SourceDecision":
        return None
    return data


def source_decision_selects_virusshare(source_decision: dict[str, Any] | None) -> bool:
    if not source_decision:
        return False
    summary = source_decision.get("source_status_summary", {})
    return summary.get("selected_route") == "virusshare_fallback"


def apply_source_decision_to_blockers(
    package_id: str,
    blockers: list[str],
    environ: dict[str, str],
    source_decision: dict[str, Any] | None,
) -> list[str]:
    if package_id != "ml_data_governed_acquisition" or not source_decision_selects_virusshare(source_decision):
        return blockers
    updated = [blocker for blocker in blockers if blocker != "missing_env:TAMANDUA_MALWAREBAZAAR_AUTH_KEY"]
    if not env_state("VIRUSSHARE_API_KEY", environ)["present"]:
        updated.append("missing_env:VIRUSSHARE_API_KEY")
    return updated


def effective_package_status(package: dict[str, Any], blockers: list[str], source_decision: dict[str, Any] | None) -> str:
    if (
        package["package_id"] == "ml_data_governed_acquisition"
        and source_decision_selects_virusshare(source_decision)
        and not blockers
    ):
        return "ready"
    return str(package["status"])


def apply_source_decision_to_dependency_blockers(
    blockers: list[str],
    source_decision: dict[str, Any] | None,
) -> list[str]:
    return blockers


def apply_source_decision_to_launch_action(action: dict[str, Any], source_decision: dict[str, Any] | None) -> dict[str, Any]:
    if not source_decision_selects_virusshare(source_decision):
        return action
    if action.get("package_id") != "ml_data_governed_acquisition" or int(action.get("wave", -1)) != 1:
        return action

    assert source_decision is not None
    summary = source_decision.get("source_status_summary", {})
    status = str(summary.get("decision_status", ""))
    if status == "ready_for_guarded_virusshare_fallback":
        validation_command = (
            ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\"
            "wave_1_virusshare_fallback_acquisition_launcher.ps1"
        )
    else:
        validation_command = (
            ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\"
            "wave_1_virusshare_fallback_readiness_launcher.ps1"
        )

    overridden = dict(action)
    overridden.update(
        {
            "package_id": "ml_data_virusshare_fallback",
            "source_decision_status": status,
            "source_decision_ref": str(source_decision.get("source", {}).get("virusshare_fallback_readiness", "")),
            "validation_command": validation_command,
            "execute_command": (
                ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\"
                "wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute"
            ),
            "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "required_env": ["TAMANDUA_ML_DATA_ROOT", "VIRUSSHARE_API_KEY"],
            "claim_boundary": (
                "Source-decision route: VirusShare fallback acquisition only. "
                "Secrets stay in process env and raw malware stays outside Git."
            ),
            "description": (
                "Run source-aware VirusShare fallback readiness/acquisition in the isolated lab; "
                "MalwareBazaar route is historical unless a new source decision selects it."
            ),
        }
    )
    return overridden


def effective_action_package_id(package_id: str, source_decision: dict[str, Any] | None) -> str:
    if package_id == "ml_data_governed_acquisition" and source_decision_selects_virusshare(source_decision):
        return "ml_data_virusshare_fallback"
    return package_id


def acquisition_receipt_ready() -> bool:
    receipt_path = ROOT / ACQUISITION_RECEIPT_ARTIFACT
    if not receipt_path.exists():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(isinstance(receipt, dict) and receipt.get("ready_for_manifest_publish") is True)


def build_next_actions(
    *,
    plan: dict[str, Any],
    package_statuses: list[dict[str, Any]],
    handoff_dir: Path,
    environ: dict[str, str],
    source_decision: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    packages_by_id = {package["package_id"]: package for package in plan["packages"]}
    emitted_env: set[str] = set()
    actions: list[dict[str, Any]] = []
    production_manifest = production_manifest_path(environ)
    sanitized_manifest_missing = not repo_relative_exists(DATASET_MANIFEST_ARTIFACT)
    if production_manifest and production_manifest.exists() and sanitized_manifest_missing:
        if acquisition_receipt_ready():
            command = publish_dataset_manifest_command(handoff_dir)
            actions.append(
                {
                    "action_type": "publish_dataset_manifest",
                    "package_id": "ml_data_governed_acquisition",
                    "wave": 1,
                    "priority": len(actions) + 1,
                    "description": "Publish sanitized hash-only dataset manifest from the external acquisition manifest.",
                    "artifact": DATASET_MANIFEST_ARTIFACT,
                    "source_artifact": str(production_manifest),
                    "validation_command": publish_dataset_manifest_validation_command(production_manifest, handoff_dir),
                    "execute_command": command,
                    "execute_guard_env": MANIFEST_PUBLISH_GUARD,
                    "claim_boundary": "Manifest publication only. Raw samples remain outside Git and this does not prove model quality.",
                }
            )
        else:
            actions.append(
                {
                    "action_type": "refresh_post_acquisition_receipts",
                    "package_id": "ml_data_governed_acquisition",
                    "wave": 1,
                    "priority": len(actions) + 1,
                    "description": "Refresh Wave 1 lab-run intake, acquisition receipt, publish receipt, ML-1 readiness, and closure gate before manifest publication.",
                    "source_artifact": str(production_manifest),
                    "validation_command": post_acquisition_refresh_command(handoff_dir),
                    "execute_guard_env": None,
                    "claim_boundary": "No-execution post-acquisition refresh only. Raw samples remain outside Git and this does not publish manifests or prove model quality.",
                }
            )

    for package_status in package_statuses:
        package = packages_by_id[package_status["package_id"]]
        if (
            package["package_id"] == "ml_data_governed_acquisition"
            and production_manifest
            and production_manifest.exists()
            and sanitized_manifest_missing
        ):
            continue
        launcher_name = PACKAGE_LAUNCHERS.get(package["package_id"])
        launcher_path = str(handoff_dir / launcher_name) if launcher_name else None
        if package_status["launch_ready"] and package_status["status"] == "ready":
            action: dict[str, Any] = {
                "action_type": "launch_package",
                "package_id": package["package_id"],
                "wave": package["wave"],
                "priority": len(actions) + 1,
                "description": package["next_action"],
                "validation_command": launcher_command(launcher_path) if launcher_path else None,
                "execute_command": launcher_command(launcher_path, execute=True) if launcher_path else None,
                "execute_guard_env": PACKAGE_EXECUTION_GUARDS.get(package["package_id"]),
                "claim_boundary": package["claim_boundary"],
            }
            actions.append(apply_source_decision_to_launch_action(action, source_decision))
            continue

        for blocker in package_status["blockers"]:
            if blocker.startswith("missing_env:"):
                env_name = blocker.split(":", 1)[1]
                if env_name in emitted_env:
                    continue
                emitted_env.add(env_name)
                placeholder = PLACEHOLDERS.get(env_name, f"<{env_name.lower()}-value>")
                actions.append(
                    {
                        "action_type": "set_required_env",
                        "package_id": effective_action_package_id(package["package_id"], source_decision),
                        "wave": package["wave"],
                        "priority": len(actions) + 1,
                        "env": env_name,
                        "placeholder": placeholder,
                        "description": f"Set non-placeholder `{env_name}` before launching dependent ML work.",
                    }
                )
            elif blocker.startswith("unsafe_env:"):
                actions.append(
                    {
                        "action_type": "fix_required_env",
                        "package_id": effective_action_package_id(package["package_id"], source_decision),
                        "wave": package["wave"],
                        "priority": len(actions) + 1,
                        "env": "TAMANDUA_ML_DATA_ROOT",
                        "description": "Point TAMANDUA_ML_DATA_ROOT outside the Git checkout and rerun status.",
                    }
                )
            elif blocker.startswith("missing_required_artifact:"):
                artifact = blocker.split(":", 1)[1]
                actions.append(
                    {
                        "action_type": "produce_required_artifact",
                        "package_id": package["package_id"],
                        "wave": package["wave"],
                        "priority": len(actions) + 1,
                        "artifact": artifact,
                        "description": package["next_action"],
                    }
                )
            elif blocker.startswith("dependency_not_evidence:"):
                parts = blocker.split(":")
                dependency_id = parts[1] if len(parts) > 1 else ""
                dependency_status = parts[2] if len(parts) > 2 else "unknown"
                dependency_evidence_state = evidence_state_from_status(dependency_status)
                actions.append(
                    {
                        "action_type": "wait_for_dependency_evidence",
                        "package_id": package["package_id"],
                        "wave": package["wave"],
                        "priority": len(actions) + 1,
                        "dependency_id": dependency_id,
                        "dependency_status": dependency_status,
                        "dependency_evidence_state": dependency_evidence_state,
                        "description": (
                            f"Complete `{dependency_id}` evidence before launching `{package['package_id']}` "
                            f"(current evidence_state=`{dependency_evidence_state}`)."
                        ),
                    }
                )

    return actions


def build_status(
    *,
    handoff_dir: Path,
    environ: dict[str, str] | None = None,
    report_id: str = "ml_execution_status",
    source_decision_path: Path | None = None,
) -> dict[str, Any]:
    env = environ if environ is not None else dict(os.environ)
    source_decision = load_source_decision(source_decision_path)
    plan = build_plan(env)
    packages_by_id = {package["package_id"]: package for package in plan["packages"]}
    package_statuses = []
    for package in plan["packages"]:
        blockers = apply_source_decision_to_blockers(
            package["package_id"],
            package_blockers(package, packages_by_id, env),
            env,
            source_decision,
        )
        blockers = apply_source_decision_to_dependency_blockers(blockers, source_decision)
        status = effective_package_status(package, blockers, source_decision)
        package_statuses.append(
            {
                "package_id": package["package_id"],
                "wave": package["wave"],
                "status": status,
                "evidence_state": evidence_state_from_status(status),
                "launch_ready": status in {"ready", "evidence_exists"} and not blockers,
                "blockers": blockers,
                "claim_boundary": package["claim_boundary"],
                "next_action": package["next_action"],
            }
        )

    wave_statuses = []
    for wave in plan["waves"]:
        wave_number = int(wave["wave"])
        wave_packages = [package for package in package_statuses if package["wave"] == wave_number]
        handoff = handoff_state(handoff_dir, wave_number)
        blockers = [
            f"package_blocked:{package['package_id']}:{','.join(package['blockers']) or package['status']}"
            for package in wave_packages
            if not package["launch_ready"]
        ]
        if not handoff["handoff_exists"]:
            blockers.append(f"missing_handoff:wave_{wave_number}_handoff.md")
        if not handoff["preflight_exists"]:
            blockers.append(f"missing_preflight:wave_{wave_number}_preflight.ps1")
        for launcher in handoff["required_launchers"]:
            if not launcher["exists"]:
                blockers.append(f"missing_launcher:{launcher['name']}")
        wave_statuses.append(
            {
                "wave": wave_number,
                "purpose": wave["purpose"],
                "parallel": wave["parallel"],
                "launch_ready": not blockers,
                "blockers": blockers,
                "handoff": handoff,
            }
        )

    required_env_names = {name for package in plan["packages"] for name in package["required_env"]}
    if source_decision_selects_virusshare(source_decision):
        required_env_names.discard("TAMANDUA_MALWAREBAZAAR_AUTH_KEY")
        required_env_names.add("VIRUSSHARE_API_KEY")
    required_env = sorted(required_env_names)
    return {
        "api_version": "tamandua.io/ml-execution-status/v1",
        "kind": "MLExecutionStatus",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-execution-status",
            "claim_boundary": "No-execution readiness status only. Does not download malware, train models, run inference, contact live services, or prove production readiness.",
        },
        "source_plan": {
            "status_counts": {
                status: sum(1 for package in package_statuses if package["status"] == status)
                for status in ["evidence_exists", "ready", "blocked_missing_artifact", "blocked_missing_env", "blocked_dependency"]
            },
            "handoff_dir": str(handoff_dir),
            "source_decision_ref": str(source_decision_path) if source_decision else None,
            "source_decision_route": (
                source_decision.get("source_status_summary", {}).get("selected_route") if source_decision else None
            ),
        },
        "required_env": [env_state(name, env) for name in required_env],
        "global_launchers": global_launcher_state(handoff_dir),
        "next_actions": build_next_actions(
            plan=plan,
            package_statuses=package_statuses,
            handoff_dir=handoff_dir,
            environ=env,
            source_decision=source_decision,
        ),
        "waves": wave_statuses,
        "packages": package_statuses,
    }


def render_markdown(status: dict[str, Any]) -> str:
    lines = [
        "# ML Execution Status",
        "",
        f"Report: `{status['metadata']['report_id']}`",
        f"Generated: `{status['metadata']['generated_at']}`",
        "",
        "## Claim Boundary",
        "",
        status["metadata"]["claim_boundary"],
        "",
        "## Required Env",
        "",
    ]
    for item in status["required_env"]:
        detail = item["value_redacted"]
        if item["name"] == "TAMANDUA_ML_DATA_ROOT":
            detail += f", outside_repo={item.get('outside_repo', False)}"
        lines.append(f"- `{item['name']}`: `{detail}`")

    lines.extend(["", "## Next Actions", ""])
    if status["next_actions"]:
        for action in status["next_actions"]:
            lines.extend(
                [
                    f"### {action['priority']}. {action['action_type']}",
                    "",
                    f"- Package: `{action['package_id']}`",
                    f"- Wave: `{action['wave']}`",
                    f"- Description: {action['description']}",
                ]
            )
            if action.get("validation_command"):
                lines.append(f"- Validation command: `{action['validation_command']}`")
            if action.get("execute_command"):
                lines.append(f"- Execute command: `{action['execute_command']}`")
            if action.get("execute_guard_env"):
                lines.append(f"- Execute guard env: `{action['execute_guard_env']}`")
            if action.get("env"):
                lines.append(f"- Env: `{action['env']}`")
            if action.get("placeholder"):
                lines.append(f"- Placeholder: `{action['placeholder']}`")
            if action.get("artifact"):
                lines.append(f"- Artifact: `{action['artifact']}`")
            if action.get("source_artifact"):
                lines.append(f"- Source artifact: `{action['source_artifact']}`")
            if action.get("dependency_id"):
                dependency_detail = action.get("dependency_evidence_state", action.get("dependency_status", "unknown"))
                lines.append(f"- Dependency: `{action['dependency_id']}` (`{dependency_detail}`)")
            lines.append("")
    else:
        lines.append("- `none`")

    lines.extend(["", "## Global Launchers", ""])
    for launcher in status.get("global_launchers", []):
        lines.append(
            f"- `{launcher['name']}`: `{'exists' if launcher['exists'] else 'missing'}` - {launcher['claim_boundary']}"
        )

    lines.extend(["", "## Waves", ""])
    for wave in status["waves"]:
        lines.extend(
            [
                f"### Wave {wave['wave']}",
                "",
                f"- Purpose: {wave['purpose']}",
                f"- Launch ready: `{wave['launch_ready']}`",
                f"- Handoff exists: `{wave['handoff']['handoff_exists']}`",
                f"- Preflight exists: `{wave['handoff']['preflight_exists']}`",
            ]
        )
        if wave["handoff"]["required_launchers"]:
            lines.append("- Required launchers:")
            lines.extend(
                f"  - `{launcher['name']}`: `{'exists' if launcher['exists'] else 'missing'}`"
                for launcher in wave["handoff"]["required_launchers"]
            )
        if wave["blockers"]:
            lines.append("- Blockers:")
            lines.extend(f"  - `{blocker}`" for blocker in wave["blockers"])
        else:
            lines.append("- Blockers: `none`")
        lines.append("")

    lines.extend(["## Packages", ""])
    for package in status["packages"]:
        lines.extend(
            [
                f"### {package['package_id']}",
                "",
                f"- Wave: `{package['wave']}`",
                f"- Status: `{package['status']}`",
                f"- Evidence state: `{package.get('evidence_state', package['status'])}`",
                f"- Launch ready: `{package['launch_ready']}`",
                f"- Claim boundary: {package['claim_boundary']}",
                f"- Next action: {package['next_action']}",
            ]
        )
        if package["blockers"]:
            lines.append("- Blockers:")
            lines.extend(f"  - `{blocker}`" for blocker in package["blockers"])
        else:
            lines.append("- Blockers: `none`")
        lines.append("")
    return "\n".join(lines)


def write_status(status: dict[str, Any], output: Path, markdown_output: Path | None = None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if markdown_output:
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.write_text(render_markdown(status), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Tamandua ML execution readiness status")
    parser.add_argument("--handoff-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--report-id", default="ml_execution_status")
    parser.add_argument("--source-decision", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    status = build_status(
        handoff_dir=Path(args.handoff_dir),
        report_id=args.report_id,
        source_decision_path=Path(args.source_decision) if args.source_decision else None,
    )
    write_status(status, Path(args.output), Path(args.markdown_output) if args.markdown_output else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
