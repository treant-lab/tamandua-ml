#!/usr/bin/env python3
"""
No-execution readiness probe for the dormant Azure ML lab standby module.

The probe reads local Terraform/docs only. It does not run terraform init,
terraform plan, terraform apply, contact Azure, acquire samples, train models,
run inference, or start services.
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
DEFAULT_MODULE_DIR = ROOT / "infra/azure/ml-lab"
DEFAULT_ADR = ROOT / "docs/architecture/adr/ADR-0001-local-first-ml-development.md"
DEFAULT_ROADMAP = ROOT / "ROADMAP.md"
DEFAULT_OUTPUT = ROOT / "docs/benchmarks/runs/20260604T-ml-lab-standby-readiness.json"
DEFAULT_MARKDOWN = ROOT / "docs/benchmarks/runs/20260604T-ml-lab-standby-readiness.md"

REQUIRED_TF_FILES = [
    "versions.tf",
    "variables.tf",
    "main.tf",
    "network.tf",
    "storage.tf",
    "bastion.tf",
]
FORBIDDEN_ACTIVE_PATHS = [
    "vm_acquisition.tf",
    "vm_training.tf",
    "outputs.tf",
    "cloud-init",
]
FORBIDDEN_STATE_PATTERNS = [
    "*.tfstate",
    "*.tfstate.backup",
    ".terraform",
    ".terraform.lock.hcl",
]
REQUIRED_UNSET_GUARD_ENV = [
    "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
    "TAMANDUA_ALLOW_ML_TRAINING",
    "TAMANDUA_ALLOW_ML_PARITY",
    "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
    "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
    "TAMANDUA_ALLOW_ML_HOLDOUT",
    "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
]


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str, **extra: Any) -> None:
    check = {"name": name, "passed": passed, "detail": detail}
    check.update(extra)
    checks.append(check)


def matched_paths(module_dir: Path, patterns: list[str]) -> list[str]:
    matches: list[str] = []
    for pattern in patterns:
        if pattern.startswith(".terraform"):
            candidate = module_dir / pattern
            if candidate.exists():
                matches.append(display_path(candidate))
            continue
        matches.extend(display_path(path) for path in module_dir.rglob(pattern))
    return sorted(set(matches))


def build_report(*, module_dir: Path, adr_path: Path, roadmap_path: Path, report_id: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    readme_path = module_dir / "README.md"
    module_exists = module_dir.exists() and module_dir.is_dir()
    readme_text = read_text(readme_path)
    normalized_readme_text = readme_text.replace("*", "").lower()
    adr_text = read_text(adr_path)
    roadmap_text = read_text(roadmap_path)
    tf_text_by_name = {name: read_text(module_dir / name) for name in REQUIRED_TF_FILES}
    all_tf_text = "\n".join(read_text(path) for path in sorted(module_dir.glob("*.tf"))) if module_exists else ""

    missing_tf_files = [name for name in REQUIRED_TF_FILES if not (module_dir / name).exists()]
    active_paths_present = [display_path(module_dir / path) for path in FORBIDDEN_ACTIVE_PATHS if (module_dir / path).exists()]
    state_paths_present = matched_paths(module_dir, FORBIDDEN_STATE_PATTERNS) if module_exists else []
    enabled_guard_env = [name for name in REQUIRED_UNSET_GUARD_ENV if os.environ.get(name)]
    vm_resource_markers = [
        'resource "azurerm_linux_virtual_machine"',
        'resource "azurerm_windows_virtual_machine"',
        'resource "azurerm_virtual_machine"',
        'resource "azurerm_network_interface"',
    ]
    present_vm_resource_markers = [marker for marker in vm_resource_markers if marker in all_tf_text]

    add_check(checks, "module_dir_exists", module_exists, display_path(module_dir))
    add_check(
        checks,
        "required_terraform_files_present",
        module_exists and not missing_tf_files,
        f"missing={missing_tf_files}",
        missing_files=missing_tf_files,
    )
    add_check(checks, "readme_exists", readme_path.exists(), display_path(readme_path))
    add_check(
        checks,
        "readme_declares_dormant_standby",
        "dormant by design" in readme_text.lower() and "local-first" in readme_text.lower(),
        display_path(readme_path),
    )
    add_check(
        checks,
        "readme_references_adr_and_roadmap",
        "ADR-0001" in readme_text and "ROADMAP" in readme_text,
        display_path(readme_path),
    )
    add_check(
        checks,
        "adr_local_first_accepted",
        adr_path.exists() and "Status**: Accepted" in adr_text and "local-first" in adr_text.lower(),
        display_path(adr_path),
    )
    add_check(
        checks,
        "roadmap_local_first_section_present",
        roadmap_path.exists() and "18.6 Setup Local Aprovado" in roadmap_text and "infra/azure/ml-lab" in roadmap_text,
        display_path(roadmap_path),
    )
    add_check(
        checks,
        "terraform_state_absent",
        not state_paths_present,
        f"state_paths={state_paths_present}",
        state_paths=state_paths_present,
    )
    add_check(
        checks,
        "active_vm_definitions_absent",
        not active_paths_present and not present_vm_resource_markers,
        f"active_paths={active_paths_present}; vm_markers={present_vm_resource_markers}",
        active_paths=active_paths_present,
        vm_resource_markers=present_vm_resource_markers,
    )
    add_check(
        checks,
        "storage_public_network_disabled",
        'public_network_access_enabled   = false' in tf_text_by_name.get("storage.tf", ""),
        "storage.tf public_network_access_enabled=false",
    )
    add_check(
        checks,
        "key_vault_default_deny",
        'default_action             = "Deny"' in tf_text_by_name.get("storage.tf", "")
        and "rbac_authorization_enabled = true" in tf_text_by_name.get("storage.tf", ""),
        "storage.tf Key Vault network ACL deny + RBAC",
    )
    add_check(
        checks,
        "compute_nsg_denies_inbound_internet",
        "DenyAllInboundInternet" in tf_text_by_name.get("network.tf", "")
        and 'direction                  = "Inbound"' in tf_text_by_name.get("network.tf", "")
        and 'access                     = "Deny"' in tf_text_by_name.get("network.tf", ""),
        "network.tf DenyAllInboundInternet",
    )
    add_check(
        checks,
        "raw_malware_guard_documented",
        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in readme_text
        and "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in adr_text,
        "README and ADR reference real acquisition guard",
    )
    add_check(
        checks,
        "no_execution_claim_boundary_documented",
        "do not apply" in normalized_readme_text
        and ("no resources are provisioned" in normalized_readme_text or "no azure spend is incurred" in normalized_readme_text),
        "README warns module must not be applied while standby",
    )
    add_check(
        checks,
        "ml_execution_guards_unset",
        not enabled_guard_env,
        f"enabled_guards={enabled_guard_env}",
        expected_unset_guards=list(REQUIRED_UNSET_GUARD_ENV),
        enabled_guards=enabled_guard_env,
    )

    passed = all(check["passed"] for check in checks)
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "module_dir_exists": check_by_name["module_dir_exists"]["passed"] is True,
        "required_terraform_files_present": check_by_name["required_terraform_files_present"]["passed"] is True,
        "readme_exists": check_by_name["readme_exists"]["passed"] is True,
        "readme_declares_dormant_standby": check_by_name["readme_declares_dormant_standby"]["passed"] is True,
        "readme_references_adr_and_roadmap": check_by_name["readme_references_adr_and_roadmap"]["passed"] is True,
        "adr_local_first_accepted": check_by_name["adr_local_first_accepted"]["passed"] is True,
        "roadmap_local_first_section_present": check_by_name["roadmap_local_first_section_present"]["passed"] is True,
        "terraform_state_absent": check_by_name["terraform_state_absent"]["passed"] is True,
        "active_vm_definitions_absent": check_by_name["active_vm_definitions_absent"]["passed"] is True,
        "storage_public_network_disabled": check_by_name["storage_public_network_disabled"]["passed"] is True,
        "key_vault_default_deny": check_by_name["key_vault_default_deny"]["passed"] is True,
        "compute_nsg_denies_inbound_internet": check_by_name["compute_nsg_denies_inbound_internet"]["passed"] is True,
        "raw_malware_guard_documented": check_by_name["raw_malware_guard_documented"]["passed"] is True,
        "no_execution_claim_boundary_documented": check_by_name["no_execution_claim_boundary_documented"]["passed"] is True,
        "ml_execution_guards_unset": check_by_name["ml_execution_guards_unset"]["passed"] is True,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "passed": passed,
    }
    return {
        "api_version": "tamandua.io/ml-lab-standby-readiness/v1",
        "kind": "MLLabStandbyReadiness",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-lab-standby-readiness",
            "claim_boundary": (
                "No-execution ML lab standby readiness only. It reads local Terraform and docs, "
                "and does not run terraform init, plan, apply, contact Azure, acquire samples, "
                "train models, run inference, benchmarks, or live services."
            ),
        },
        "configuration": {
            "module_dir": display_path(module_dir),
            "readme": display_path(readme_path),
            "adr": display_path(adr_path),
            "roadmap": display_path(roadmap_path),
            "required_tf_files": list(REQUIRED_TF_FILES),
            "forbidden_active_paths": list(FORBIDDEN_ACTIVE_PATHS),
            "forbidden_state_patterns": list(FORBIDDEN_STATE_PATTERNS),
            "required_unset_guard_env": list(REQUIRED_UNSET_GUARD_ENV),
        },
        "source_status_summary": source_status_summary,
        "passed": passed,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Lab Standby Readiness",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Passed: `{report['passed']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Source Status Summary",
        "",
    ]
    for key, value in report["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, default=DEFAULT_MODULE_DIR)
    parser.add_argument("--adr", type=Path, default=DEFAULT_ADR)
    parser.add_argument("--roadmap", type=Path, default=DEFAULT_ROADMAP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260604T_ml_lab_standby_readiness")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        module_dir=args.module_dir,
        adr_path=args.adr,
        roadmap_path=args.roadmap,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_lab_standby_readiness={'pass' if report['passed'] else 'fail'} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
