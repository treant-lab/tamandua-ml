#!/usr/bin/env python3
"""
Emit a no-push publication audit for Tamandua standalone mirrors.

The audit reads tools/mirror_deploy/mirror_manifest.json and local mirror
staging state. It does not sync, commit, push, tag, or contact anything except
git remote metadata checks through `git ls-remote`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_MANIFEST = ROOT / "tools/mirror_deploy/mirror_manifest.json"
DEFAULT_OUTPUT = ROOT / "docs/benchmarks/runs/20260618T-ml-mirror-publication-audit.json"
DEFAULT_MARKDOWN = ROOT / "docs/benchmarks/runs/20260618T-ml-mirror-publication-audit.md"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def run_git(repo: Path, args: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=check,
        text=True,
        capture_output=True,
    )


def resolve_staging_root(manifest_path: Path, manifest: dict[str, Any], override: Path | None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    return (manifest_path.parent / str(manifest["staging_root"])).resolve()


def remote_state(repo: Path) -> dict[str, Any]:
    result = run_git(repo, ["ls-remote", "origin"])
    if result.returncode != 0:
        return {"state": "missing", "head": "", "detail": "origin_missing_or_unreachable"}
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return {"state": "empty", "head": "", "detail": "origin_empty"}
    head = lines[0].split("\t", 1)[0]
    return {"state": "has_content", "head": head[:8], "detail": "origin_has_content"}


def porcelain_entries(repo: Path) -> list[str]:
    result = run_git(repo, ["status", "--porcelain"])
    if result.returncode != 0:
        return []
    return [line for line in result.stdout.splitlines() if line.strip()]


def top_level_dirty(entries: list[str]) -> list[str]:
    levels: set[str] = set()
    for entry in entries:
        path = entry[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        levels.add(path.replace("\\", "/").split("/", 1)[0])
    return sorted(levels)


def tracked_file_count(repo: Path) -> int:
    result = run_git(repo, ["ls-files"])
    if result.returncode != 0:
        return 0
    return len([line for line in result.stdout.splitlines() if line.strip()])


def short_head(repo: Path) -> str:
    result = run_git(repo, ["rev-parse", "--short", "HEAD"])
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def resolve_manifest_ref(path_ref: str) -> Path:
    path = Path(path_ref)
    return path if path.is_absolute() else ROOT / path


def experimental_release_gate_state(component: dict[str, Any]) -> dict[str, Any]:
    gate = component.get("experimental_release_gate", {})
    if not isinstance(gate, dict):
        gate = {}
    status = str(gate.get("status", "active"))
    readiness_ref = str(gate.get("latest_platform_readiness_audit", ""))
    readiness_path = resolve_manifest_ref(readiness_ref) if readiness_ref else None
    evidence = {
        "status": status,
        "latest_platform_readiness_audit": readiness_ref,
        "readiness_audit_exists": bool(readiness_path and readiness_path.exists()),
        "production_candidate_ready": False,
        "completion_state": "missing",
        "proven": 0,
        "total_requirements": 0,
        "goal_missing_requirements": 0,
        "missing_requirement_ids": [],
        "next_unproven_requirement_id": "unknown",
        "next_unproven_requirement_phase": "unknown",
        "next_unproven_execute_guard_env": "unknown",
        "completion_requirements": [],
    }
    if readiness_path and readiness_path.exists():
        try:
            report = load_json(readiness_path)
            summary = report.get("completion_summary", {}) if isinstance(report.get("completion_summary"), dict) else {}
            requirements = [
                {
                    "requirement_id": str(requirement.get("requirement_id", "")),
                    "lane": str(requirement.get("lane", "")),
                    "status": str(requirement.get("status", "")),
                    "title": str(requirement.get("title", "")),
                }
                for requirement in report.get("completion_requirements", [])
                if isinstance(requirement, dict)
            ]
            evidence.update(
                {
                    "production_candidate_ready": bool(report.get("production_candidate_ready")),
                    "completion_state": str(summary.get("completion_state", "unknown")),
                    "proven": int(summary.get("proven") or 0),
                    "total_requirements": int(summary.get("total_requirements") or 0),
                    "goal_missing_requirements": int(summary.get("goal_missing_requirements") or 0),
                    "missing_requirement_ids": [
                        str(requirement_id)
                        for requirement_id in summary.get("missing_requirement_ids", [])
                    ],
                    "next_unproven_requirement_id": str(summary.get("next_unproven_requirement_id", "unknown")),
                    "next_unproven_requirement_phase": str(
                        summary.get("next_unproven_requirement_phase", "unknown")
                    ),
                    "next_unproven_execute_guard_env": str(
                        summary.get("next_unproven_execute_guard_env", "unknown")
                    ),
                    "completion_requirements": requirements,
                }
            )
        except (OSError, ValueError, json.JSONDecodeError):
            evidence["completion_state"] = "invalid_readiness_audit"
    cleared = (
        status == "cleared"
        and evidence["readiness_audit_exists"]
        and evidence["production_candidate_ready"]
        and evidence["completion_state"] == "complete"
    )
    evidence["cleared"] = cleared
    return evidence


def component_state(component: dict[str, Any], staging_root: Path) -> dict[str, Any]:
    name = str(component["name"])
    repo = staging_root / name
    exists = repo.exists()
    is_git_repo = (repo / ".git").exists()
    entries = porcelain_entries(repo) if is_git_repo else []
    hold = bool(component.get("hold", False))
    remote = remote_state(repo) if is_git_repo else {"state": "missing", "head": "", "detail": "staging_repo_missing"}
    build_deferred = component.get("build") is None
    blockers: list[str] = []
    clearance_criteria: list[dict[str, Any]] = []
    if not exists:
        blockers.append("staging_repo_missing")
    if exists and not is_git_repo:
        blockers.append("staging_repo_not_git")
    if hold:
        blockers.append("manifest_hold_active")
    if entries:
        blockers.append("staging_dirty")
    if remote["state"] == "missing":
        blockers.append("remote_missing_or_unreachable")

    if name == "tamandua-ml":
        artifact_policy = component.get("artifact_policy", {})
        initial_publication_decision = component.get("initial_publication_decision", {})
        experimental_gate = experimental_release_gate_state(component)
        artifact_policy_resolved = (
            isinstance(artifact_policy, dict)
            and artifact_policy.get("status") == "resolved"
            and bool(artifact_policy.get("source_mirror_policy"))
            and bool(artifact_policy.get("release_artifact_policy"))
        )
        initial_publication_decision_recorded = (
            remote["state"] != "empty"
            or (
                isinstance(initial_publication_decision, dict)
                and initial_publication_decision.get("status") in {"approved", "deferred", "rejected"}
                and bool(initial_publication_decision.get("reason"))
            )
        )
        standalone_validation_defined = not build_deferred
        if not experimental_gate["cleared"]:
            blockers.append("ml_experimental_release_gate_active")
        if entries:
            blockers.append("ml_staging_dirty")
        if remote["state"] == "empty" and not initial_publication_decision_recorded:
            blockers.append("ml_remote_empty_initial_publish_requires_explicit_release_decision")
        if not artifact_policy_resolved:
            blockers.append("ml_artifact_policy_unresolved")
        if not standalone_validation_defined:
            blockers.append("ml_standalone_validation_deferred")
        experimental_gate_criterion_evidence = dict(experimental_gate)
        experimental_gate_criterion_evidence.pop("completion_requirements", None)
        clearance_criteria = [
            {
                "id": "ml_manifest_hold_removed",
                "passed": not hold,
                "evidence": str(component.get("hold_reason", "")),
            },
            {
                "id": "ml_experimental_release_gate_cleared",
                "passed": bool(experimental_gate["cleared"]),
                "evidence": json.dumps(experimental_gate_criterion_evidence, sort_keys=True),
            },
            {
                "id": "ml_staging_clean",
                "passed": len(entries) == 0,
                "evidence": ",".join(top_level_dirty(entries)) or "clean",
            },
            {
                "id": "ml_artifact_policy_resolved",
                "passed": artifact_policy_resolved,
                "evidence": json.dumps(artifact_policy, sort_keys=True) if artifact_policy else "missing",
            },
            {
                "id": "ml_standalone_validation_defined",
                "passed": standalone_validation_defined,
                "evidence": str(component.get("build_note", "")),
            },
            {
                "id": "ml_initial_publication_decision_recorded",
                "passed": initial_publication_decision_recorded,
                "evidence": (
                    json.dumps(initial_publication_decision, sort_keys=True)
                    if initial_publication_decision
                    else str(remote["state"])
                ),
            },
        ]
    push_ready = bool(
        exists
        and is_git_repo
        and not hold
        and len(entries) == 0
        and remote["state"] in {"empty", "has_content"}
        and not blockers
    )
    return {
        "name": name,
        "wave": component.get("wave"),
        "hold": hold,
        "hold_reason": str(component.get("hold_reason", "")),
        "staging_path": str(repo),
        "staging_exists": exists,
        "git_repo": is_git_repo,
        "tracked_files": tracked_file_count(repo) if is_git_repo else 0,
        "local_head": short_head(repo) if is_git_repo else "",
        "remote": remote,
        "dirty_count": len(entries),
        "dirty_top_levels": top_level_dirty(entries),
        "build_deferred": build_deferred,
        "build_note": str(component.get("build_note", "")),
        "artifact_policy": component.get("artifact_policy", {}),
        "initial_publication_decision": component.get("initial_publication_decision", {}),
        "experimental_release_gate": component.get("experimental_release_gate", {}),
        "experimental_release_gate_evidence": experimental_gate if name == "tamandua-ml" else {},
        "publication_blockers": sorted(set(blockers)),
        "clearance_criteria": clearance_criteria,
        "push_ready": push_ready,
        "publication_decision": "ready_to_push" if push_ready else ("hold_do_not_push" if hold else "not_ready"),
    }


def build_report(*, report_id: str, manifest_path: Path, staging_root: Path | None = None) -> dict[str, Any]:
    mirror_manifest = load_json(manifest_path)
    resolved_staging = resolve_staging_root(manifest_path, mirror_manifest, staging_root)
    components = [component_state(component, resolved_staging) for component in mirror_manifest["components"]]
    ml = next((component for component in components if component["name"] == "tamandua-ml"), None)
    ready = [component["name"] for component in components if component["push_ready"]]
    held = [component["name"] for component in components if component["hold"]]
    dirty = [component["name"] for component in components if int(component["dirty_count"]) > 0]
    remote_empty = [component["name"] for component in components if component["remote"]["state"] == "empty"]
    ml_blockers = list(ml["publication_blockers"]) if ml else ["tamandua_ml_component_missing"]
    ml_clearance = list(ml["clearance_criteria"]) if ml else []
    ml_experimental_gate = ml.get("experimental_release_gate_evidence", {}) if ml else {}
    return {
        "api_version": "tamandua.io/ml-mirror-publication-audit/v1",
        "kind": "MLMirrorPublicationAudit",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-mirror-publication-audit",
            "claim_boundary": (
                "No-push mirror publication audit only. Does not sync, commit, push, tag, "
                "publish releases, run acquisition, train models, or run benchmarks."
            ),
        },
        "source": {
            "manifest": str(manifest_path),
            "staging_root": str(resolved_staging),
            "component_count": len(components),
        },
        "components": components,
        "summary": {
            "component_count": len(components),
            "push_ready_count": len(ready),
            "push_ready_components": ready,
            "held_components": held,
            "dirty_components": dirty,
            "remote_empty_components": remote_empty,
            "tamandua_ml_present": ml is not None,
            "tamandua_ml_hold": bool(ml and ml["hold"]),
            "tamandua_ml_dirty_count": int(ml["dirty_count"]) if ml else 0,
            "tamandua_ml_remote_state": str(ml["remote"]["state"]) if ml else "missing",
            "tamandua_ml_publication_ready": bool(ml and ml["push_ready"]),
            "tamandua_ml_publication_decision": str(ml["publication_decision"]) if ml else "missing",
            "tamandua_ml_publication_blockers": ml_blockers,
            "tamandua_ml_clearance_criteria": ml_clearance,
            "tamandua_ml_experimental_release_gate_evidence": ml_experimental_gate,
            "recommended_next_action": (
                "keep_tamandua_ml_mirror_on_hold_until_experimental_release_gate_clears"
                if ml and ml["hold"]
                else "review_dirty_or_missing_mirror_state"
            ),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# ML Mirror Publication Audit",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Tamandua ML publication ready: `{summary['tamandua_ml_publication_ready']}`",
        f"Tamandua ML decision: `{summary['tamandua_ml_publication_decision']}`",
        f"Recommended next action: `{summary['recommended_next_action']}`",
        "",
        "## Summary",
        "",
        f"- Components: `{summary['component_count']}`",
        f"- Push-ready components: `{summary['push_ready_count']}`",
        f"- Held components: `{', '.join(summary['held_components']) or 'none'}`",
        f"- Dirty components: `{', '.join(summary['dirty_components']) or 'none'}`",
        f"- Empty remotes: `{', '.join(summary['remote_empty_components']) or 'none'}`",
        "",
        "## Components",
        "",
        "| Component | Hold | Dirty | Remote | Decision |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for component in report["components"]:
        lines.append(
            "| {name} | `{hold}` | `{dirty}` | `{remote}` | `{decision}` |".format(
                name=component["name"],
                hold=component["hold"],
                dirty=component["dirty_count"],
                remote=component["remote"]["state"],
                decision=component["publication_decision"],
            )
        )
    lines.extend(["", "## Tamandua ML Publication Blockers", ""])
    for blocker in summary.get("tamandua_ml_publication_blockers", []):
        lines.append(f"- `{blocker}`")
    lines.extend(["", "## Tamandua ML Clearance Criteria", ""])
    for criterion in summary.get("tamandua_ml_clearance_criteria", []):
        lines.append(
            f"- `{criterion['id']}`: `{criterion['passed']}` - {criterion['evidence']}"
        )
    gate = summary.get("tamandua_ml_experimental_release_gate_evidence", {})
    if gate:
        lines.extend(
            [
                "",
                "## Tamandua ML Experimental Gate Evidence",
                "",
                f"- Readiness audit: `{gate.get('latest_platform_readiness_audit', '')}`",
                f"- Production candidate ready: `{gate.get('production_candidate_ready')}`",
                f"- Completion state: `{gate.get('completion_state')}`",
                f"- Proven requirements: `{gate.get('proven')}/{gate.get('total_requirements')}`",
                f"- Missing goal requirements: `{gate.get('goal_missing_requirements')}`",
                f"- Next unproven requirement: `{gate.get('next_unproven_requirement_id')}`",
                f"- Next phase: `{gate.get('next_unproven_requirement_phase')}`",
                f"- Execute guard env: `{gate.get('next_unproven_execute_guard_env')}`",
                f"- Missing requirement ids: `{', '.join(gate.get('missing_requirement_ids', [])) or 'none'}`",
                "",
                "### Platform Requirements",
                "",
            ]
        )
        for requirement in gate.get("completion_requirements", []):
            lines.append(
                "- `{requirement_id}` ({lane}): `{status}` - {title}".format(
                    requirement_id=requirement.get("requirement_id", ""),
                    lane=requirement.get("lane", ""),
                    status=requirement.get("status", ""),
                    title=requirement.get("title", ""),
                )
            )
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--staging-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260618T_ml_mirror_publication_audit")
    args = parser.parse_args()

    report = build_report(report_id=args.report_id, manifest_path=args.manifest, staging_root=args.staging_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(
        "ml_mirror_publication_audit="
        f"{report['summary']['tamandua_ml_publication_decision']} json={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
