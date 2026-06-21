from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def resolve_test_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in (current.parents[3], current.parents[1]):
        if (candidate / "tools/detection_validation/validate_ml_contracts.py").is_file():
            return candidate
    return current.parents[3]


ROOT = resolve_test_root()
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
if not SCRIPTS.exists():
    SCRIPTS = ROOT / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

from generate_model_contract import build_contract, is_passed_production_candidate, load_json  # noqa: E402
from validate_ml_contracts import validate_model_contract  # noqa: E402


TEMPLATE = load_json(ROOT / "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json")


def write_onnx_metadata(path: Path, **overrides: object) -> bytes:
    metadata = {
        "contract_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
        "model_contract_type": "malware_smell_onnx",
        "input_shape": [1, 3, 64, 64],
        "num_classes": 8,
        "opset_version": 17,
    }
    metadata.update(overrides)
    content = json.dumps(metadata, sort_keys=True).encode("utf-8")
    path.write_bytes(content)
    return content


def production_candidate_report() -> dict:
    return {
        "metadata": {"report_id": "ml_prod_candidate_v1_ml1"},
        "lane": "ML-1",
        "subject": {"version": "ml-prod-candidate-v1"},
        "dataset": {
            "dataset_id": "ml-prod-candidate-v1",
            "manifest_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            "sample_counts": {"total": 20000, "malware": 10000, "goodware": 10000, "unknown": 0},
        },
        "quality_gate": {"status": "pass"},
    }


def production_candidate_manifest() -> dict:
    return {
        "metadata": {
            "dataset_id": "ml-prod-candidate-v1",
            "purpose": "training",
        }
    }


def test_build_contract_promotes_passed_ml1_candidate(tmp_path: Path) -> None:
    onnx_model = tmp_path / "malware_smell.onnx"
    onnx_model.write_bytes(b"candidate-onnx")
    metadata = tmp_path / "malware_smell.json"
    metadata_bytes = write_onnx_metadata(metadata)

    contract = build_contract(
        template=TEMPLATE,
        report=production_candidate_report(),
        manifest=production_candidate_manifest(),
        contract_id="malware-smell-onnx-ml-prod-candidate-v1",
        version="ml-prod-candidate-v1",
        onnx_model=onnx_model,
    )

    validate_model_contract(contract, Path("memory://ml-prod-candidate-v1-model-contract.json"))
    assert contract["metadata"]["contract_id"] == "malware-smell-onnx-ml-prod-candidate-v1"
    assert contract["artifact"]["file_name"] == "malware_smell.onnx"
    assert contract["artifact"]["sha256"] == hashlib.sha256(b"candidate-onnx").hexdigest()
    assert contract["artifact"]["size_bytes"] == len(b"candidate-onnx")
    assert contract["artifact"]["metadata_file"] == "malware_smell.json"
    assert contract["artifact"]["metadata_sha256_required"] is True
    assert contract["artifact"]["metadata_sha256"] == hashlib.sha256(metadata_bytes).hexdigest()
    assert contract["artifact"]["metadata_size_bytes"] == len(metadata_bytes)
    assert contract["quality_gates"]["status"] == "pass"
    assert contract["quality_gates"]["checks"][1]["name"] == "ml1_benchmark_quality_gate"
    assert contract["quality_gates"]["checks"][3]["name"] == "agent_release_boundary_declared"
    assert contract["quality_gates"]["checks"][4]["name"] == "onnx_metadata_candidate_binding"
    assert all(check["status"] == "pass" for check in contract["quality_gates"]["checks"])


def test_build_contract_rejects_non_candidate_promotion(tmp_path: Path) -> None:
    report = production_candidate_report()
    report["quality_gate"]["status"] = "partial"
    report["dataset"]["sample_counts"]["goodware"] = 0
    onnx_model = tmp_path / "malware_smell.onnx"
    onnx_model.write_bytes(b"candidate-onnx")
    metadata = tmp_path / "malware_smell.json"
    write_onnx_metadata(metadata)

    passed, reasons = is_passed_production_candidate(report, production_candidate_manifest())
    contract = build_contract(
        template=TEMPLATE,
        report=report,
        manifest=production_candidate_manifest(),
        contract_id="malware-smell-onnx-ml-prod-candidate-v1",
        version="ml-prod-candidate-v1",
        onnx_model=onnx_model,
    )

    assert passed is False
    assert "benchmark quality gate is 'partial'" in reasons
    assert "benchmark must include malware and goodware samples" in reasons
    assert contract["quality_gates"]["status"] == "fail"


def test_build_contract_requires_existing_onnx_artifact(tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"

    try:
        build_contract(
            template=TEMPLATE,
            report=production_candidate_report(),
            manifest=production_candidate_manifest(),
            contract_id="malware-smell-onnx-ml-prod-candidate-v1",
            version="ml-prod-candidate-v1",
            onnx_model=missing,
        )
    except FileNotFoundError as exc:
        assert "ONNX model artifact does not exist" in str(exc)
    else:
        raise AssertionError("expected missing ONNX artifact to fail")


def test_build_contract_requires_existing_onnx_metadata_sidecar(tmp_path: Path) -> None:
    onnx_model = tmp_path / "malware_smell.onnx"
    onnx_model.write_bytes(b"candidate-onnx")

    try:
        build_contract(
            template=TEMPLATE,
            report=production_candidate_report(),
            manifest=production_candidate_manifest(),
            contract_id="malware-smell-onnx-ml-prod-candidate-v1",
            version="ml-prod-candidate-v1",
            onnx_model=onnx_model,
        )
    except FileNotFoundError as exc:
        assert "ONNX metadata sidecar does not exist" in str(exc)
    else:
        raise AssertionError("expected missing ONNX metadata sidecar to fail")


def test_build_contract_fails_quality_gate_when_onnx_metadata_ref_is_not_candidate(tmp_path: Path) -> None:
    onnx_model = tmp_path / "malware_smell.onnx"
    onnx_model.write_bytes(b"candidate-onnx")
    metadata = tmp_path / "malware_smell.json"
    write_onnx_metadata(metadata, contract_ref="docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json")

    contract = build_contract(
        template=TEMPLATE,
        report=production_candidate_report(),
        manifest=production_candidate_manifest(),
        contract_id="malware-smell-onnx-ml-prod-candidate-v1",
        version="ml-prod-candidate-v1",
        onnx_model=onnx_model,
    )

    metadata_check = next(check for check in contract["quality_gates"]["checks"] if check["name"] == "onnx_metadata_candidate_binding")
    assert contract["quality_gates"]["status"] == "fail"
    assert metadata_check["status"] == "fail"
    assert "ONNX metadata contract_ref" in metadata_check["notes"]


def test_build_contract_rejects_invalid_onnx_metadata_sidecar(tmp_path: Path) -> None:
    onnx_model = tmp_path / "malware_smell.onnx"
    onnx_model.write_bytes(b"candidate-onnx")
    metadata = tmp_path / "malware_smell.json"
    metadata.write_text("not-json", encoding="utf-8")

    try:
        build_contract(
            template=TEMPLATE,
            report=production_candidate_report(),
            manifest=production_candidate_manifest(),
            contract_id="malware-smell-onnx-ml-prod-candidate-v1",
            version="ml-prod-candidate-v1",
            onnx_model=onnx_model,
        )
    except ValueError as exc:
        assert "ONNX metadata sidecar is not valid JSON" in str(exc)
    else:
        raise AssertionError("expected invalid ONNX metadata sidecar to fail")
