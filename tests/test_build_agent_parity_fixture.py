from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys
import pytest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

from build_agent_parity_fixture import build_fixture  # noqa: E402
from validate_ml_contracts import validate_agent_parity_fixture  # noqa: E402


class FakeIo:
    def __init__(self, name: str) -> None:
        self.name = name
        self.shape = [1, 3, 64, 64] if name == "input" else [1, 8]
        self.type = "tensor(float)"


class FakeSession:
    def get_inputs(self) -> list[FakeIo]:
        return [FakeIo("input")]

    def get_outputs(self) -> list[FakeIo]:
        return [FakeIo("output")]

    def run(self, _outputs, _inputs) -> list[np.ndarray]:
        return [np.array([[0.8, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.08]], dtype=np.float32)]


class FakeOrt:
    __version__ = "1.23.2"


def test_build_fixture_uses_supplied_model_contract_ref(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "malware_smell.onnx"
    model.write_bytes(b"onnx")
    metadata = tmp_path / "malware_smell.json"
    metadata.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("build_agent_parity_fixture.load_session", lambda _path: (FakeOrt(), FakeSession()))

    fixture = build_fixture(
        Namespace(
            onnx_model=str(model),
            fixture_id="ml_prod_candidate_v1_ml3_agent_parity_fixture",
            model_contract_ref="docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
            git_commit="workspace",
            image_size=64,
            max_delta=1e-4,
        )
    )

    assert fixture["model_contract_ref"] == "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"
    assert fixture["onnx_model"]["metadata_sha256"]
    assert len(fixture["samples"]) == 6
    validate_agent_parity_fixture(fixture, Path("memory://ml-prod-candidate-v1-ml3-agent-parity-fixture.json"))


def test_build_fixture_requires_onnx_metadata_sidecar(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "malware_smell.onnx"
    model.write_bytes(b"onnx")
    monkeypatch.setattr("build_agent_parity_fixture.load_session", lambda _path: (FakeOrt(), FakeSession()))

    with pytest.raises(FileNotFoundError, match="metadata sidecar"):
        build_fixture(
            Namespace(
                onnx_model=str(model),
                fixture_id="ml_prod_candidate_v1_ml3_agent_parity_fixture",
                model_contract_ref="docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
                git_commit="workspace",
                image_size=64,
                max_delta=1e-4,
            )
        )
