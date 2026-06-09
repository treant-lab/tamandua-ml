from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_local_training_readiness import build_report  # noqa: E402


def write_valid_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path, Path, Path]:
    dockerfile = tmp_path / "docker" / "training-lab" / "Dockerfile"
    compose = tmp_path / "docker" / "training-lab" / "docker-compose.yml"
    dockerfile.parent.mkdir(parents=True)
    dockerfile.write_text(
        """
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
RUN pip install "uv>=0.4.0"
RUN uv pip install --system "torch>=2.1.0" "onnxruntime-gpu>=1.18.0"
RUN useradd trainer
USER trainer
""",
        encoding="utf-8",
    )
    compose.write_text(
        """
services:
  trainer:
    network_mode: none
    deploy:
      resources:
        reservations:
          devices:
            - capabilities: [gpu]
    environment:
      NVIDIA_VISIBLE_DEVICES: all
    volumes:
      - target: /workspace/datasets
        read_only: true
      - target: /workspace/apps/tamandua_ml
        read_only: true
""",
        encoding="utf-8",
    )
    gitattributes = tmp_path / ".gitattributes"
    gitattributes.write_text(
        "\n".join(
            f"{pattern} filter=lfs diff=lfs merge=lfs -text"
            for pattern in ["*.onnx", "*.pt", "*.safetensors", "*.pkl", "*.gguf", "*.tflite", "*.mlmodel"]
        ),
        encoding="utf-8",
    )
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text(
        "\n".join(
            [
                "docs/benchmarks/runs/*-artifacts/*.pt",
                "docs/benchmarks/runs/*-artifacts/*.pth",
                "docs/benchmarks/runs/*-artifacts/*.pkl",
                "docs/benchmarks/runs/*-artifacts/*.npz",
                "docs/benchmarks/runs/*-artifacts/*.onnx",
            ]
        ),
        encoding="utf-8",
    )
    verifier = tmp_path / "scripts" / "local-training" / "verify_environment.py"
    verifier.parent.mkdir(parents=True)
    verifier.write_text("docker_nvidia_runtime gpu_vram_sufficient git_lfs_installed overall_passed\n", encoding="utf-8")
    lifecycle = tmp_path / "docs" / "MODEL_LIFECYCLE.md"
    lifecycle.parent.mkdir(parents=True)
    lifecycle.write_text(
        """
docker compose -f docker/training-lab/docker-compose.yml up trainer
git lfs install
network_mode: none
datasets/manifest.json
TAMANDUA_ALLOW_ML_REAL_ACQUISITION
""",
        encoding="utf-8",
    )
    adr = tmp_path / "docs" / "architecture" / "adr" / "ADR-0001-local-first-ml-development.md"
    adr.parent.mkdir(parents=True)
    adr.write_text("local-first\n", encoding="utf-8")
    workflow = tmp_path / ".github" / "workflows" / "ml-training-lab-smoke.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(
        """
jobs:
  build-training-lab:
    steps:
      - uses: docker/build-push-action@v6
        with:
          file: docker/training-lab/Dockerfile
          push: false
""",
        encoding="utf-8",
    )
    return dockerfile, compose, gitattributes, gitignore, verifier, lifecycle, adr, workflow


def build_from_paths(paths: tuple[Path, Path, Path, Path, Path, Path, Path, Path]) -> dict:
    dockerfile, compose, gitattributes, gitignore, verifier, lifecycle, adr, workflow = paths
    return build_report(
        dockerfile_path=dockerfile,
        compose_path=compose,
        gitattributes_path=gitattributes,
        gitignore_path=gitignore,
        verifier_path=verifier,
        model_lifecycle_path=lifecycle,
        adr_path=adr,
        ci_workflow_path=workflow,
        report_id="test",
        tracked_artifacts=[],
        git_index_available=True,
    )


def test_local_training_readiness_passes_for_static_stack(tmp_path: Path) -> None:
    report = build_from_paths(write_valid_inputs(tmp_path))

    assert report["passed"] is True
    assert report["source_status_summary"]["compose_trainer_network_disabled"] is True
    assert report["source_status_summary"]["gitattributes_lfs_patterns_present"] is True
    assert report["source_status_summary"]["gitignore_artifact_binaries_ignored"] is True
    assert report["source_status_summary"]["git_index_artifact_binaries_untracked"] is True
    assert report["source_status_summary"]["ci_workflow_builds_training_dockerfile"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])


def test_local_training_readiness_rejects_networked_trainer(tmp_path: Path) -> None:
    paths = write_valid_inputs(tmp_path)
    paths[1].write_text(paths[1].read_text(encoding="utf-8").replace("network_mode: none", "network_mode: bridge"), encoding="utf-8")

    report = build_from_paths(paths)

    assert report["passed"] is False
    assert report["source_status_summary"]["compose_trainer_network_disabled"] is False


def test_local_training_readiness_rejects_missing_lfs_pattern(tmp_path: Path) -> None:
    paths = write_valid_inputs(tmp_path)
    paths[2].write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")

    report = build_from_paths(paths)

    assert report["passed"] is False
    assert report["source_status_summary"]["gitattributes_lfs_patterns_present"] is False
    check = next(item for item in report["checks"] if item["name"] == "gitattributes_lfs_patterns_present")
    assert "*.pt" in check["missing_lfs"]


def test_local_training_readiness_rejects_missing_artifact_ignore_pattern(tmp_path: Path) -> None:
    paths = write_valid_inputs(tmp_path)
    paths[3].write_text("docs/benchmarks/runs/*-artifacts/*.onnx\n", encoding="utf-8")

    report = build_from_paths(paths)

    assert report["passed"] is False
    assert report["source_status_summary"]["gitignore_artifact_binaries_ignored"] is False
    check = next(item for item in report["checks"] if item["name"] == "gitignore_artifact_binaries_ignored")
    assert "docs/benchmarks/runs/*-artifacts/*.pt" in check["missing_artifact_ignores"]


def test_local_training_readiness_rejects_tracked_artifact_binary(tmp_path: Path) -> None:
    paths = write_valid_inputs(tmp_path)
    dockerfile, compose, gitattributes, gitignore, verifier, lifecycle, adr, workflow = paths
    report = build_report(
        dockerfile_path=dockerfile,
        compose_path=compose,
        gitattributes_path=gitattributes,
        gitignore_path=gitignore,
        verifier_path=verifier,
        model_lifecycle_path=lifecycle,
        adr_path=adr,
        ci_workflow_path=workflow,
        report_id="test",
        tracked_artifacts=["docs/benchmarks/runs/smoke-artifacts/malware_smell.onnx"],
        git_index_available=True,
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["git_index_artifact_binaries_untracked"] is False
    check = next(item for item in report["checks"] if item["name"] == "git_index_artifact_binaries_untracked")
    assert "docs/benchmarks/runs/smoke-artifacts/malware_smell.onnx" in check["tracked_artifact_binaries"]


def test_local_training_readiness_rejects_unavailable_git_index_scan(tmp_path: Path) -> None:
    paths = write_valid_inputs(tmp_path)
    dockerfile, compose, gitattributes, gitignore, verifier, lifecycle, adr, workflow = paths
    report = build_report(
        dockerfile_path=dockerfile,
        compose_path=compose,
        gitattributes_path=gitattributes,
        gitignore_path=gitignore,
        verifier_path=verifier,
        model_lifecycle_path=lifecycle,
        adr_path=adr,
        ci_workflow_path=workflow,
        report_id="test",
        tracked_artifacts=[],
        git_index_available=False,
        git_index_error="git unavailable",
    )

    assert report["passed"] is False
    assert report["source_status_summary"]["git_index_artifact_binaries_untracked"] is False
    check = next(item for item in report["checks"] if item["name"] == "git_index_artifact_binaries_untracked")
    assert check["git_index_available"] is False
    assert check["git_index_error"] == "git unavailable"
