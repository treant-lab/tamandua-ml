from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = next(
    candidate
    for candidate in (
        Path(__file__).resolve().parents[1] / "scripts",
        ROOT / "apps" / "tamandua_ml" / "scripts",
    )
    if (candidate / "benchmark_inference.py").is_file()
)
sys.path.insert(0, str(SCRIPTS))

from benchmark_inference import build_dry_run_contract_report, parse_batch_sizes


def test_parse_batch_sizes_rejects_empty_or_non_positive_values() -> None:
    assert parse_batch_sizes("1, 4,8") == [1, 4, 8]

    with pytest.raises(Exception):
        parse_batch_sizes("")
    with pytest.raises(Exception):
        parse_batch_sizes("1,0")
    with pytest.raises(Exception):
        parse_batch_sizes("1,nope")


def test_dry_run_contract_report_uses_synthetic_parity_metadata_only() -> None:
    args = Namespace(
        pytorch_model="models/pytorch",
        onnx_model="models/model.onnx",
        image_size=64,
        iterations=5,
        no_accuracy_check=False,
    )

    report = build_dry_run_contract_report(args, [1, 2])

    assert report["api_version"] == "tamandua.io/inference-benchmark-contract/v1"
    assert report["execution"]["status"] == "not_run"
    assert report["execution"]["batch_sizes"] == [1, 2]
    assert report["planned_backends"] == [
        "pytorch_cpu",
        "pytorch_cuda_if_available",
        "onnx_cpu",
        "onnx_cuda_if_available",
        "onnx_tensorrt_if_available",
    ]
    assert len(report["parity_fixture_inputs"]) >= 4
    for sample in report["parity_fixture_inputs"]:
        assert sample["source"] == "synthetic://tamandua/benchmark-inference-parity"
        assert len(sample["sha256"]) == 64
        assert "binary_content" not in sample
    json.dumps(report)


def test_benchmark_inference_cli_dry_run_does_not_require_model_artifacts(tmp_path: Path) -> None:
    output = tmp_path / "inference-contract.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "benchmark_inference.py"),
            "--pytorch-model",
            str(tmp_path / "missing-pytorch"),
            "--onnx-model",
            str(tmp_path / "missing.onnx"),
            "--batch-sizes",
            "1,2",
            "--iterations",
            "3",
            "--output",
            str(output),
            "--dry-run-contract",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Dry-run contract saved to:" in completed.stdout
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["execution"]["status"] == "not_run"
    assert report["subject"]["onnx_model"].endswith("missing.onnx")
