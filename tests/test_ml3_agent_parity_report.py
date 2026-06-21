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
    write_fixture_with_id(path, fixture_id="test_fixture", onnx_path="model.onnx")


def write_fixture_with_id(path: Path, *, fixture_id: str, onnx_path: str) -> None:
    path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-agent-parity-fixture/v1",
                "kind": "MLAgentParityFixture",
                "metadata": {
                    "fixture_id": fixture_id,
                    "created_at": "2026-06-04T00:00:00+00:00",
                    "created_by": "test",
                    "git_commit": "workspace",
                    "claim_boundary": "Synthetic fixture only.",
                },
                "onnx_model": {
                    "path": onnx_path,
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


def write_win_template_probe(path: Path, *, inference_status: str = "not_run") -> None:
    predictions = (
        [
            {
                "sample_id": "win_template_pe_minimal_benign",
                "sha256": "a" * 64,
                "prediction": "benign",
                "confidence": 0.91,
            }
        ]
        if inference_status == "completed"
        else []
    )
    path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-win-template-probe/v1",
                "kind": "MLWinTemplateProbe",
                "metadata": {
                    "generated_at": "2026-06-20T00:00:00+00:00",
                    "created_by": "test",
                    "claim_boundary": "Safe WIN-TEMPLATE probe fixture.",
                },
                "win_template_target": {
                    "hostname": "WIN-TEMPLATE",
                    "agent_id": "agent-123",
                    "server_host": "192.0.2.10",
                    "transport": "local_fixture_probe",
                    "endpoint_contacted": False,
                    "requires_live_backend_for_agent_bound_run": True,
                },
                "model": {"checkpoint_present": False},
                "fixtures": [
                    {
                        "sample_id": "win_template_pe_minimal_benign",
                        "label": "goodware_fixture",
                        "fixture_type": "minimal_pe_like",
                        "file_type": "pe",
                        "source": "synthetic://tamandua/win-template/ml-probe/minimal-pe",
                        "size_bytes": 256,
                        "sha256": "a" * 64,
                    }
                ],
                "inference": {
                    "status": inference_status,
                    "reason": "test",
                    "prediction_summary": {"total": 1, "malicious": 0, "benign": 1, "other": 0}
                    if inference_status == "completed"
                    else None,
                    "predictions": predictions,
                },
                "safe_fixture_behavior_summary": {
                    "scope": "safe_synthetic_win_template_fixtures",
                    "all_fixtures_declared_non_malware": True,
                    "fixture_count": 1,
                    "local_inference_completed": inference_status == "completed",
                    "malicious_prediction_count": 0,
                    "suspicious_prediction_count": 0,
                    "false_positive_candidate_sample_ids": [],
                    "suspicious_candidate_sample_ids": [],
                    "safe_fixture_ids": ["win_template_pe_minimal_benign"],
                    "claim_boundary": (
                        "A malicious or suspicious verdict here is model behavior on non-malware synthetic fixtures. "
                        "It is a false-positive candidate for investigation, not malware detection evidence."
                    ),
                    "production_gate_impact": "no_go_for_detection_claims",
                },
            }
        ),
        encoding="utf-8",
    )


def args(**overrides) -> argparse.Namespace:
    defaults = {
        "fixture": "",
        "cargo_output": None,
        "agent_results": None,
        "win_template_probe": None,
        "report_id": "ml_prod_candidate_v1_ml3",
        "model_version": "ml-smoke-fixture-v1",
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
    assert report["subject"]["version"] == "ml-smoke-fixture-v1"
    assert report["dataset"]["sample_counts"] == {"total": 1, "malware": 0, "goodware": 0, "unknown": 1}
    assert report["quality_gate"]["status"] == "partial"
    assert report["metrics"]["verdict_agreement"] is None
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_fixture_cli")["status"] == "pass"
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_agent_onnx_parity")[
        "status"
    ] == "not_run"
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "win_template_ml_probe")[
        "status"
    ] == "not_run"
    assert next(
        check for check in report["quality_gate"]["checks"] if check["name"] == "production_candidate_fixture_identity"
    )["status"] == "pass"


def test_build_report_attaches_safe_win_template_probe_without_promoting_to_pass(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.json"
    cargo_output = tmp_path / "cargo.log"
    win_template_probe = tmp_path / "win-template-probe.json"
    write_fixture(fixture)
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=test_fixture\nsample_count=1\n",
        encoding="utf-8",
    )
    write_win_template_probe(win_template_probe, inference_status="completed")

    report = build_report(
        args(
            fixture=str(fixture),
            cargo_output=str(cargo_output),
            win_template_probe=str(win_template_probe),
        )
    )
    probe_check = next(check for check in report["quality_gate"]["checks"] if check["name"] == "win_template_ml_probe")
    probe_artifact = next(artifact for artifact in report["artifacts"] if artifact["name"] == "win_template_ml_probe")

    assert report["quality_gate"]["status"] == "partial"
    assert probe_check["status"] == "pass"
    assert '"inference_status": "completed"' in probe_check["details"]
    assert '"safe_fixture_behavior_summary_present": true' in probe_check["details"]
    assert '"production_gate_impact": "no_go_for_detection_claims"' in probe_check["details"]
    assert probe_artifact["sha256"] is not None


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
    assert report["environment"]["onnxruntime_version"] == "1.21.0"
    assert report["environment"]["onnxruntime_version_source"] == "fixture"
    assert "runner_onnxruntime_python_version" in report["environment"]
    assert "runner_ort_dylib_path" in report["environment"]
    assert report["metrics"]["verdict_agreement"] == 1.0
    assert report["metrics"]["confidence_delta_p95"] == 0.00001
    assert next(check for check in report["quality_gate"]["checks"] if check["name"] == "rust_agent_onnx_parity")[
        "status"
    ] == "pass"


def test_build_report_rejects_smoke_fixture_when_version_claims_prod_candidate(tmp_path: Path) -> None:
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

    report = build_report(
        args(
            fixture=str(fixture),
            cargo_output=str(cargo_output),
            agent_results=str(agent_results),
            model_version="ml-prod-candidate-v1",
        )
    )
    identity_check = next(
        check for check in report["quality_gate"]["checks"] if check["name"] == "production_candidate_fixture_identity"
    )

    assert report["quality_gate"]["status"] == "fail"
    assert identity_check["status"] == "fail"
    assert '"identity_matches_model_version": false' in identity_check["details"]


def test_build_report_accepts_prod_candidate_identity_when_agent_results_pass(tmp_path: Path) -> None:
    fixture = tmp_path / "ml-prod-candidate-v1-fixture.json"
    cargo_output = tmp_path / "cargo.log"
    agent_results = tmp_path / "agent-results.json"
    write_fixture_with_id(
        fixture,
        fixture_id="ml-prod-candidate-v1-ml3-agent-parity-fixture",
        onnx_path="docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx",
    )
    cargo_output.write_text(
        "validated ML-3 agent parity fixture\nfixture_id=ml-prod-candidate-v1-ml3-agent-parity-fixture\nsample_count=1\n",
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

    report = build_report(
        args(
            fixture=str(fixture),
            cargo_output=str(cargo_output),
            agent_results=str(agent_results),
            model_version="ml-prod-candidate-v1",
        )
    )
    identity_check = next(
        check for check in report["quality_gate"]["checks"] if check["name"] == "production_candidate_fixture_identity"
    )

    assert report["quality_gate"]["status"] == "pass"
    assert identity_check["status"] == "pass"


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
