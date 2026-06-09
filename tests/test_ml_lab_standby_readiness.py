from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_lab_standby_readiness import REQUIRED_UNSET_GUARD_ENV, build_report  # noqa: E402


def write_valid_module(tmp_path: Path) -> tuple[Path, Path, Path]:
    module = tmp_path / "infra" / "azure" / "ml-lab"
    module.mkdir(parents=True)
    (module / "versions.tf").write_text("terraform { required_version = \">= 1.6.0\" }\n", encoding="utf-8")
    (module / "variables.tf").write_text("variable \"enable_bastion\" { default = true }\n", encoding="utf-8")
    (module / "main.tf").write_text("locals { name_prefix = \"tamandua-ml-lab\" }\n", encoding="utf-8")
    (module / "network.tf").write_text(
        """
resource "azurerm_network_security_group" "compute" {
  security_rule {
    name                       = "DenyAllInboundInternet"
    direction                  = "Inbound"
    access                     = "Deny"
  }
}
""",
        encoding="utf-8",
    )
    (module / "storage.tf").write_text(
        """
resource "azurerm_key_vault" "lab" {
  network_acls {
    default_action             = "Deny"
  }
  rbac_authorization_enabled = true
}
resource "azurerm_storage_account" "lab" {
  public_network_access_enabled   = false
}
""",
        encoding="utf-8",
    )
    (module / "bastion.tf").write_text('resource "azurerm_bastion_host" "lab" {}\n', encoding="utf-8")
    (module / "README.md").write_text(
        """
# Azure ML lab

Status: dormant by design. Local-first ML development is active.
See ADR-0001 and ROADMAP. Until one of these is true, do not apply this module.
Until then, no Azure spend is incurred and no resources are provisioned.
Real acquisition uses TAMANDUA_ALLOW_ML_REAL_ACQUISITION.
""",
        encoding="utf-8",
    )
    adr = tmp_path / "docs" / "architecture" / "adr" / "ADR-0001-local-first-ml-development.md"
    adr.parent.mkdir(parents=True)
    adr.write_text(
        "Status**: Accepted\nlocal-first\nTAMANDUA_ALLOW_ML_REAL_ACQUISITION\n",
        encoding="utf-8",
    )
    roadmap = tmp_path / "ROADMAP.md"
    roadmap.write_text("18.6 Setup Local Aprovado\ninfra/azure/ml-lab\n", encoding="utf-8")
    return module, adr, roadmap


def test_lab_standby_readiness_passes_for_dormant_module(tmp_path: Path, monkeypatch) -> None:
    module, adr, roadmap = write_valid_module(tmp_path)
    for name in REQUIRED_UNSET_GUARD_ENV:
        monkeypatch.delenv(name, raising=False)

    report = build_report(module_dir=module, adr_path=adr, roadmap_path=roadmap, report_id="test")

    assert report["passed"] is True
    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source_status_summary"]["active_vm_definitions_absent"] is True
    assert report["source_status_summary"]["terraform_state_absent"] is True
    assert report["source_status_summary"]["ml_execution_guards_unset"] is True


def test_lab_standby_readiness_rejects_terraform_state(tmp_path: Path) -> None:
    module, adr, roadmap = write_valid_module(tmp_path)
    (module / "terraform.tfstate").write_text("{}", encoding="utf-8")

    report = build_report(module_dir=module, adr_path=adr, roadmap_path=roadmap, report_id="test")

    assert report["passed"] is False
    assert report["source_status_summary"]["terraform_state_absent"] is False
    check = next(item for item in report["checks"] if item["name"] == "terraform_state_absent")
    assert check["state_paths"]


def test_lab_standby_readiness_rejects_active_vm_definition(tmp_path: Path) -> None:
    module, adr, roadmap = write_valid_module(tmp_path)
    (module / "vm_acquisition.tf").write_text(
        'resource "azurerm_linux_virtual_machine" "acquisition" {}\n',
        encoding="utf-8",
    )

    report = build_report(module_dir=module, adr_path=adr, roadmap_path=roadmap, report_id="test")

    assert report["passed"] is False
    assert report["source_status_summary"]["active_vm_definitions_absent"] is False
    check = next(item for item in report["checks"] if item["name"] == "active_vm_definitions_absent")
    assert check["active_paths"]
    assert check["vm_resource_markers"]


def test_lab_standby_readiness_rejects_enabled_ml_guard(tmp_path: Path, monkeypatch) -> None:
    module, adr, roadmap = write_valid_module(tmp_path)
    monkeypatch.setenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", "1")

    report = build_report(module_dir=module, adr_path=adr, roadmap_path=roadmap, report_id="test")

    assert report["passed"] is False
    assert report["source_status_summary"]["ml_execution_guards_unset"] is False
    check = next(item for item in report["checks"] if item["name"] == "ml_execution_guards_unset")
    assert check["enabled_guards"] == ["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"]
