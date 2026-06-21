from __future__ import annotations

import sys
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave2_ml2_ml3_readiness_probe as probe  # noqa: E402


def candidate_ml1_report() -> dict:
    return {
        "lane": "ML-1",
        "dataset": {
            "dataset_id": "ml-prod-candidate-v1",
            "manifest_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            "sample_counts": {"total": 2, "malware": 1, "goodware": 1, "unknown": 0},
        },
        "quality_gate": {"status": "pass"},
    }


def write_ml1_readiness(path: Path, *, ready: bool = True, mismatch_count: int = 0, guards_unset: bool = True) -> None:
    path.write_text(
        json.dumps(
            {
                "ready_for_ml1_candidate": ready,
                "blockers": [] if ready else ["blocked"],
                "source": {
                    "source_status_summary": {
                        "ml_execution_master_handoff_lab_guard_proof_mismatch_count": mismatch_count,
                        "ml_execution_master_handoff_ml_lab_standby_guards_unset": guards_unset,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def write_onnx_metadata(
    path: Path,
    *,
    contract_ref: str = "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
    input_shape: list[int] | None = None,
    num_classes: int = 8,
    opset_version: int = 17,
) -> None:
    path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-model-contract/v1",
                "contract_ref": contract_ref,
                "model_contract_type": "malware_smell_onnx",
                "input_name": "input",
                "output_name": "output",
                "input_shape": input_shape or [1, 3, 64, 64],
                "num_classes": num_classes,
                "opset_version": opset_version,
                "image_size": 64,
                "preprocessing_version": "binary_to_image_64_rgb_v1",
            }
        ),
        encoding="utf-8",
    )


def write_model_contract(
    path: Path,
    onnx_model: Path,
    *,
    sha256: str | None = None,
    size_bytes: int | None = None,
    metadata_sha256: str | None = None,
    metadata_size_bytes: int | None = None,
) -> None:
    metadata_path = onnx_model.with_suffix(".json")
    path.write_text(
        json.dumps(
            {
                "artifact": {
                    "sha256": sha256 or hashlib.sha256(onnx_model.read_bytes()).hexdigest(),
                    "size_bytes": size_bytes if size_bytes is not None else onnx_model.stat().st_size,
                    "metadata_sha256": metadata_sha256
                    or (hashlib.sha256(metadata_path.read_bytes()).hexdigest() if metadata_path.exists() else ""),
                    "metadata_size_bytes": metadata_size_bytes
                    if metadata_size_bytes is not None
                    else (metadata_path.stat().st_size if metadata_path.exists() else 0),
                }
            }
        ),
        encoding="utf-8",
    )


def rustc_probe(*, meets_minimum: bool = True) -> dict:
    return {
        "present": True,
        "version": "rustc 1.88.0 (test)" if meets_minimum else "rustc 1.86.0 (test)",
        "version_tuple": [1, 88, 0] if meets_minimum else [1, 86, 0],
        "meets_minimum": meets_minimum,
        "detail": "rustc test",
    }


def ort_probe(
    *,
    configured: bool = True,
    exists: bool = True,
    is_dll: bool = True,
    meets_minimum: bool = True,
) -> dict:
    return {
        "configured": configured,
        "path": "D:/tamandua_ml_lab/tools/onnxruntime.dll" if configured else "",
        "exists": exists,
        "is_dll": is_dll,
        "version": "1.23.2" if meets_minimum else "1.10.0",
        "version_tuple": [1, 23, 2] if meets_minimum else [1, 10, 0],
        "meets_minimum": meets_minimum,
        "detail": "onnxruntime test",
    }


def test_build_report_blocks_on_missing_candidate_artifacts(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_readiness = tmp_path / "ml1-readiness.json"

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=tmp_path / "ml-prod-candidate-v1-ml1.json",
        onnx_model=tmp_path / "malware_smell.onnx",
        onnx_metadata=tmp_path / "malware_smell.json",
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "wave2_ml1_readiness_blocked" in report["blockers"]
    assert "missing_ml1_benchmark_report" in report["blockers"]
    assert "missing_candidate_onnx_model" in report["blockers"]
    assert report["source"]["ml1_report_validation"] == "missing"
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert report["operator_sequence"][1]["required_env"]["ORT_DYLIB_PATH"] == "D:/tamandua_ml_lab/tools/onnxruntime.dll"
    assert next(check for check in report["checks"] if check["name"] == "ml1_report_quality_gate_passed")["passed"] is False
    assert next(check for check in report["checks"] if check["name"] == "candidate_onnx_model_nonempty")["passed"] is False
    assert report["operator_sequence"][1]["required_env"]["TAMANDUA_ALLOW_ML_PARITY"] == "1"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_PARITY = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_PARITY -ErrorAction SilentlyContinue"
    )


def test_build_report_ready_when_candidate_artifacts_exist(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    model_contract = tmp_path / "ml-prod-candidate-v1-model-contract.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_model_contract(model_contract, onnx_model)
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is True
    assert report["blockers"] == []
    assert report["source"]["source_status_summary"]["wave2_ml1_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["wave2_ml1_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["required_inputs_present"] == 5
    assert report["source"]["source_status_summary"]["rustc_meets_minimum_for_agent_onnx_parity"] is True
    assert report["source"]["source_status_summary"]["ort_dylib_meets_minimum_for_agent_onnx_parity"] is True
    assert report["source"]["source_status_summary"]["candidate_onnx_model_size_bytes"] == 4
    assert report["source"]["source_status_summary"]["candidate_onnx_model_sha256"]
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_interface_valid"] is True
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_input_shape"] == [1, 3, 64, 64]
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_num_classes"] == 8
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_opset_version"] == 17
    assert report["source"]["source_status_summary"]["ml1_model_contract_artifact_sha256_matches_onnx"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_artifact_size_matches_onnx"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_metadata_sha256_matches_sidecar"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_metadata_size_matches_sidecar"] is True
    assert report["source"]["source_status_summary"]["candidate_onnx_model_canonical_path"] is True
    assert "-Execute" not in report["operator_sequence"][0]["command"]
    assert "-Execute" in report["operator_sequence"][1]["command"]
    assert "$env:TAMANDUA_ALLOW_ML_PARITY" not in report["operator_sequence"][1]["command"]


def test_build_report_blocks_when_model_contract_is_missing(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=tmp_path / "ml-prod-candidate-v1-model-contract.json",
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "missing_ml1_model_contract" in report["blockers"]
    assert report["source"]["ml1_model_contract_validation"] == "missing"


def test_build_report_blocks_when_model_contract_hash_does_not_match_onnx(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    model_contract = tmp_path / "ml-prod-candidate-v1-model-contract.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_model_contract(model_contract, onnx_model, sha256="0" * 64)
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "ml1_model_contract_onnx_sha_mismatch" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_contract_artifact_sha256_matches_onnx"] is False


def test_build_report_blocks_when_model_contract_metadata_hash_does_not_match_sidecar(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    model_contract = tmp_path / "ml-prod-candidate-v1-model-contract.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_model_contract(model_contract, onnx_model, metadata_sha256="0" * 64)
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "ml1_model_contract_onnx_metadata_sha_mismatch" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_contract_metadata_sha256_matches_sidecar"] is False


def test_build_report_blocks_when_onnx_metadata_uses_wrong_contract_ref(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"), contract_ref="docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json")
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "candidate_onnx_metadata_wrong_contract_ref" in report["blockers"]
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_contract_ref"] == (
        "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json"
    )


def test_build_report_blocks_when_onnx_metadata_interface_drifts(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"), input_shape=[1, 1, 64, 64], num_classes=2, opset_version=16)
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "candidate_onnx_metadata_wrong_interface" in report["blockers"]
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_interface_valid"] is False
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_input_shape"] == [1, 1, 64, 64]
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_num_classes"] == 2
    assert report["source"]["source_status_summary"]["candidate_onnx_metadata_opset_version"] == 16


def test_build_report_blocks_noncanonical_onnx_path(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "other-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "candidate_onnx_model_not_canonical_path" in report["blockers"]
    assert report["source"]["source_status_summary"]["candidate_onnx_model_canonical_path"] is False
    assert report["source"]["source_status_summary"]["candidate_onnx_model_sha256"]


def test_build_report_blocks_when_ml1_lab_guard_proof_mismatches(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness, mismatch_count=1)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "wave2_ml1_lab_guard_proof_mismatch" in report["blockers"]


def test_build_report_blocks_when_ml1_lab_guards_are_set(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness, guards_unset=False)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "wave2_ml1_lab_execution_guards_set" in report["blockers"]


def test_build_report_blocks_when_rustc_is_below_agent_onnx_minimum(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe(meets_minimum=False))
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe())
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "rustc_below_minimum_for_agent_onnx_parity" in report["blockers"]
    assert report["source"]["source_status_summary"]["rustc_minimum_version"] == "1.88.0"


def test_build_report_blocks_when_ort_dylib_path_is_missing(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe(configured=False, exists=False, meets_minimum=False))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "missing_env:ORT_DYLIB_PATH" in report["blockers"]
    assert report["source"]["source_status_summary"]["ort_dylib_path_configured_for_agent_onnx_parity"] is False
    assert report["operator_sequence"][1]["required_env"]["ORT_DYLIB_PATH"] == "<compatible onnxruntime.dll>"


def test_build_report_blocks_when_ort_dylib_is_below_agent_onnx_minimum(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    onnx_model = tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    onnx_model.parent.mkdir()
    onnx_model.write_bytes(b"onnx")
    write_onnx_metadata(onnx_model.with_suffix(".json"))
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "rustc_version_probe", lambda: rustc_probe())
    monkeypatch.setattr(probe, "onnxruntime_dylib_probe", lambda: ort_probe(meets_minimum=False))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(5)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        onnx_model=onnx_model,
        onnx_metadata=onnx_model.with_suffix(".json"),
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml2_ml3_parity"] is False
    assert "ort_dylib_below_minimum_for_agent_onnx_parity" in report["blockers"]
    assert report["source"]["source_status_summary"]["ort_dylib_minimum_version"] == "1.23.0"
