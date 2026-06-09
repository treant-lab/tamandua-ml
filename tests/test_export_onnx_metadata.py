from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from export_onnx import DEFAULT_CONTRACT_REF, build_metadata  # noqa: E402


def args(**overrides) -> Namespace:
    values = {
        "contract_ref": DEFAULT_CONTRACT_REF,
        "image_size": 64,
        "latent_dim": 256,
        "num_classes": 8,
        "opset": 17,
        "no_pretrained": False,
    }
    values.update(overrides)
    return Namespace(**values)


def test_build_metadata_defaults_to_canonical_fixture_contract() -> None:
    metadata = build_metadata(args())

    assert metadata["contract_ref"] == "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json"
    assert metadata["input_shape"] == [1, 3, 64, 64]
    assert metadata["model_contract_type"] == "malware_smell_onnx"


def test_build_metadata_accepts_candidate_contract_ref() -> None:
    metadata = build_metadata(args(contract_ref="docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"))

    assert metadata["contract_ref"] == "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"
