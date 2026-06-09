from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml3_agent_parity_report import build_report  # noqa: E402


def write_fixture(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-agent-parity-fixture/v1",
                "kind": "MLAgentParityFixture",
                "metadata": {
                    "fixture_id": "test_fixture",
                    "created_at": "2026-06-04T00:00:00+00:00",
                    "created_by": "test",
                    "git_commit": "workspace",
                    "claim_boundary": "Synthetic fixture only.",
                },
                "onnx_model": {
                    "path": "model.onnx",
                    "sha256": "A" * 64,
                    "metadata_path": None,
                    "metadata_sha256": None,
                },
                "environment": {"onnxruntime_version": "1.21.0"},
                "input": {
                    "name": "input",
                    "shape": ["batch_size", 3, 64, 64],
                    "preprocessing": "binary_to_image_64_rgb_v1",
                },
                "agent_tolerance": {"max_abs_probability_delta": 0.0001},
                "samples": [{"sample_id": "sample-1"}],
            }
        ),
        encoding="utf-8",
    )


def args(**overrides) -> argparse.Namespace:
    defaults = {
        "fixture": "",
        "cargo_output": None,
        "agent_results": None,
        "report_id": "ml_prod_candidate_v1_ml3",
        "model_version": "ml-prod-candidate-v1",
        "git_commit": "workspace",
        "quality_status": "partial",
        "require_cargo_fixture_validation": True,
        "parity_details": "Rust fixture contract only.",
        "claim_boundary": "ML-3 partial report; Rust ONNX parity is not proven.",
        "command_ref": [],
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_build_report_marks_fixture_only_ml3_as_partial(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    write_fixture(fixture)
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=test_fixture\nsample_count=1\n",
        encoding="utf-8",
    )

    report = build_report(args(fixture=str(fixture), cargo_output=str(cargo_output)))

    assert report["lane"] == "ML-3"
    assert report["subject"]["version"] == "ml-prod-candidate-v1"
    assert report["dataset"]["sample_counts"] == {"total": 1, "malware": 0, "goodware": 0, "unknown": 1}
    assert report["quality_gate"]["status"] == "partial"
    assert report["metrics"]["verdict_agreement"] is None
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_fixture_cli")["status"] == "pass"
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_agent_onnx_parity")[
        "status"
    ] == "not_run"


def test_build_report_fails_when_required_cargo_fixture_validation_is_missing(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    write_fixture(fixture)
    cargo_output.write_text("sample_count=1\n", encoding="utf-8")

    report = build_report(args(fixture=str(fixture), cargo_output=str(cargo_output), quality_status="pass"))

    assert report["quality_gate"]["status"] == "fail"
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_fixture_cli")[
        "status"
    ] == "fail"


def test_build_report_marks_real_agent_onnx_results_as_pass(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    agent_results = tmp_path / "agent-results.json"
    write_fixture(fixture)
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=test_fixture\nsample_count=1\n",
        encoding="utf-8",
    )
    agent_results.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-agent-onnx-parity-results/v1",
                "kind": "MLAgentOnnxParityResults",
                "sample_count": 1,
                "verdict_agreement": 1.0,
                "max_abs_probability_delta": 0.00001,
                "allowed_max_abs_probability_delta": 0.0001,
                "passed": True,
            }
        ),
        encoding="utf-8",
    )

    report = build_report(args(fixture=str(fixture), cargo_output=str(cargo_output), agent_results=str(agent_results)))

    assert report["quality_gate"]["status"] == "pass"
    assert report["metrics"]["verdict_agreement"] == 1.0
    assert report["metrics"]["confidence_delta_p95"] == 0.00001
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_agent_onnx_parity")[
        "status"
    ] == "pass"


def test_build_report_rejects_agent_results_sample_count_mismatch(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    agent_results = tmp_path / "agent-results.json"
    write_fixture(fixture)
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=test_fixture\nsample_count=1\n",
        encoding="utf-8",
    )
    agent_results.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-agent-onnx-parity-results/v1",
                "kind": "MLAgentOnnxParityResults",
                "sample_count": 0,
                "verdict_agreement": 1.0,
                "max_abs_probability_delta": 0.00001,
                "allowed_max_abs_probability_delta": 0.0001,
                "passed": True,
            }
        ),
        encoding="utf-8",
    )

    report = build_report(args(fixture=str(fixture), cargo_output=str(cargo_output), agent_results=str(agent_results)))
    parity_check = next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_agent_onnx_parity")

    assert report["quality_gate"]["status"] == "fail"
    assert parity_check["status"] == "fail"
    assert '"sample_count_matches_fixture": false' in parity_check["details"]


def test_build_report_rejects_agent_results_above_fixture_tolerance(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    agent_results = tmp_path / "agent-results.json"
    write_fixture(fixture)
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=test_fixture\nsample_count=1\n",
        encoding="utf-8",
    )
    agent_results.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-agent-onnx-parity-results/v1",
                "kind": "MLAgentOnnxParityResults",
                "sample_count": 1,
                "verdict_agreement": 1.0,
                "max_abs_probability_delta": 0.001,
                "allowed_max_abs_probability_delta": 0.001,
                "passed": True,
            }
        ),
        encoding="utf-8",
    )

    report = build_report(args(fixture=str(fixture), cargo_output=str(cargo_output), agent_results=str(agent_results)))
    parity_check = next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_agent_onnx_parity")

    assert report["quality_gate"]["status"] == "fail"
    assert parity_check["status"] == "fail"
    assert '"max_abs_probability_delta_within_tolerance": false' in parity_check["details"]


def test_build_report_rejects_cargo_fixture_sample_count_mismatch_when_required(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    write_fixture(fixture)
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=test_fixture\nsample_count=2\n",
        encoding="utf-8",
    )

    report = build_report(args(fixture=str(fixture), cargo_output=str(cargo_output)))
    cargo_check = next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_fixture_cli")

    assert report["quality_gate"]["status"] == "fail"
    assert cargo_check["status"] == "fail"
    assert '"sample_count_matches_fixture": false' in cargo_check["details"]
