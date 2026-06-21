import argparse
import json
from pathlib import Path

from scripts.ml3_agent_production_gap_audit import build_report


def write_smoke_report(path: Path, *, boundary: str | None = None) -> None:
    payload = {
        "quality_gate": {"status": "pass"},
        "claim_boundary": boundary
        or (
            "ML-3 smoke agent-side evidence; it does not satisfy the canonical "
            "ml-prod-candidate-v1 ML-3 gate or prove malware detection."
        ),
        "subject": {"version": "ml-smoke-fixture-v1"},
        "artifacts": [{"name": "win_template_ml_probe", "path": "probe.json"}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def args(tmp_path: Path, smoke_report: Path) -> argparse.Namespace:
    return argparse.Namespace(
        smoke_report=str(smoke_report),
        canonical_report=str(tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json"),
        model_contract=str(tmp_path / "ml-prod-candidate-v1-model-contract.json"),
        onnx_metadata=str(tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.json"),
        output=str(tmp_path / "audit.json"),
        markdown_output=None,
        report_id="unit",
    )


def test_build_report_blocks_production_when_only_smoke_parity_exists(tmp_path: Path) -> None:
    smoke_report = tmp_path / "smoke.json"
    write_smoke_report(smoke_report)

    report = build_report(args(tmp_path, smoke_report))

    assert report["quality_gate"]["status"] == "pass"
    assert report["summary"]["status"] == "blocked"
    assert report["summary"]["smoke_agent_onnx_parity_available"] is True
    assert report["summary"]["win_template_context_available"] is True
    assert report["summary"]["canonical_ml3_agent_parity_ready"] is False
    assert report["summary"]["unblocks_ml5_platform_replay"] is False
    assert "missing_canonical_ml3_agent_parity_report" in report["blockers"]
    assert report["summary"]["next_required_guard"] == "TAMANDUA_ALLOW_ML_PARITY"


def test_build_report_fails_when_smoke_boundary_does_not_block_production(tmp_path: Path) -> None:
    smoke_report = tmp_path / "smoke.json"
    write_smoke_report(smoke_report, boundary="ML-3 parity passed.")

    report = build_report(args(tmp_path, smoke_report))

    assert report["quality_gate"]["status"] == "fail"
    boundary_check = next(
        check for check in report["quality_gate"]["checks"] if check["name"] == "smoke_report_does_not_unblock_production"
    )
    assert boundary_check["status"] == "fail"
