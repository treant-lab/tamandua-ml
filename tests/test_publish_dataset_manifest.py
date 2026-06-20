from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

import pytest

from publish_dataset_manifest import build_contract_manifest, load_json, main
from validate_ml_contracts import validate_dataset_manifest


def production_manifest() -> dict:
    return {
        "version": "1.0.0",
        "created_at": "2026-06-04T19:10:00Z",
        "statistics": {"total_samples": 4},
        "holdout_sources": [],
        "splits": {
            "train": [
                {
                    "sha256": "a" * 64,
                    "file_size": 123,
                    "label": "malware",
                    "file_type": "pe",
                    "family": "emotet",
                    "tags": ["emotet"],
                    "detection_rate": 0.9,
                },
                {
                    "sha256": "b" * 64,
                    "file_size": 456,
                    "label": "goodware",
                    "file_type": "pe",
                    "is_signed": True,
                },
            ],
            "val": [
                {
                    "sha256": "c" * 64,
                    "file_size": 789,
                    "label": "malware",
                    "file_type": "pe",
                    "family": "loader",
                }
            ],
            "test": [
                {
                    "sha256": "d" * 64,
                    "file_size": 321,
                    "label": "goodware",
                    "file_type": "pe",
                }
            ],
        },
    }


def test_build_contract_manifest_validates_dataset_contract(tmp_path: Path) -> None:
    source_path = tmp_path / "production" / "manifest.json"
    output_path = tmp_path / "published.json"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(json.dumps(production_manifest()), encoding="utf-8")

    manifest = build_contract_manifest(
        production_manifest(),
        source_manifest_path=source_path,
        output_path=output_path,
        dataset_id="ml-prod-candidate-v1",
        git_commit="workspace",
        created_by="test",
    )

    validate_dataset_manifest(manifest, Path("memory://published.json"))
    assert manifest["storage"]["raw_samples_in_git"] is False
    assert manifest["storage"]["raw_sample_storage"] == "external://tamandua-ml-production/ml-prod-candidate-v1"
    assert str(tmp_path) not in manifest["storage"]["raw_sample_storage"]
    assert manifest["quality_gates"]["status"] == "partial"
    assert {sample["split"] for sample in manifest["samples"]} == {"train", "validation", "test"}
    assert all(sample["storage_ref"].startswith("external://") for sample in manifest["samples"])
    assert all("/val/" not in sample["storage_ref"] for sample in manifest["samples"])
    assert any("/validation/" in sample["storage_ref"] for sample in manifest["samples"])


def test_build_contract_manifest_preserves_virusshare_source(tmp_path: Path) -> None:
    payload = production_manifest()
    payload["splits"]["train"][0]["source"] = "virusshare"
    payload["splits"]["train"][0]["tags"] = ["virusshare", "archive_00400"]
    source_path = tmp_path / "production" / "manifest.json"
    output_path = tmp_path / "published.json"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(json.dumps(payload), encoding="utf-8")

    manifest = build_contract_manifest(
        payload,
        source_manifest_path=source_path,
        output_path=output_path,
        dataset_id="ml-prod-candidate-v1",
        git_commit="workspace",
        created_by="test",
    )

    validate_dataset_manifest(manifest, Path("memory://published.json"))
    sources = {source["source_id"]: source for source in manifest["sources"]}
    samples = {sample["sha256"]: sample for sample in manifest["samples"]}
    assert "virusshare_production" in sources
    assert sources["virusshare_production"]["source_type"] == "virusshare"
    assert samples["a" * 64]["source_id"] == "virusshare_production"
    assert samples["a" * 64]["label_source"] == "other"


def test_publish_dataset_manifest_cli_writes_output(tmp_path: Path, monkeypatch) -> None:
    source_path = tmp_path / "production" / "manifest.json"
    output_path = tmp_path / "published.json"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(json.dumps(production_manifest()), encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "publish_dataset_manifest.py",
            "--production-manifest",
            str(source_path),
            "--output",
            str(output_path),
            "--dataset-id",
            "ml-prod-candidate-v1",
        ],
    )

    assert main() == 0
    payload = load_json(output_path)
    validate_dataset_manifest(payload, output_path)


def test_build_contract_manifest_rejects_duplicate_sample_hash(tmp_path: Path) -> None:
    payload = production_manifest()
    payload["splits"]["test"][0]["sha256"] = payload["splits"]["train"][0]["sha256"]

    with pytest.raises(ValueError, match="duplicate sample hash"):
        build_contract_manifest(
            payload,
            source_manifest_path=tmp_path / "production" / "manifest.json",
            output_path=tmp_path / "published.json",
            dataset_id="ml-prod-candidate-v1",
            git_commit="workspace",
            created_by="test",
        )


def test_build_contract_manifest_rejects_non_hex_sample_hash(tmp_path: Path) -> None:
    payload = production_manifest()
    payload["splits"]["train"][0]["sha256"] = "z" * 64

    with pytest.raises(ValueError, match="64 hex chars"):
        build_contract_manifest(
            payload,
            source_manifest_path=tmp_path / "production" / "manifest.json",
            output_path=tmp_path / "published.json",
            dataset_id="ml-prod-candidate-v1",
            git_commit="workspace",
            created_by="test",
        )


def test_build_contract_manifest_rejects_vx_training_samples(tmp_path: Path) -> None:
    payload = production_manifest()
    payload["splits"]["train"][0]["source_type"] = "vx_underground"

    with pytest.raises(ValueError, match="reserved for holdout"):
        build_contract_manifest(
            payload,
            source_manifest_path=tmp_path / "production" / "manifest.json",
            output_path=tmp_path / "published.json",
            dataset_id="ml-prod-candidate-v1",
            git_commit="workspace",
            created_by="test",
        )


def test_build_contract_manifest_rejects_source_manifest_inside_repo() -> None:
    with pytest.raises(ValueError, match="outside the repository"):
        build_contract_manifest(
            production_manifest(),
            source_manifest_path=ROOT / "docs" / "benchmarks" / "runs" / "manifest.json",
            output_path=ROOT / "docs" / "benchmarks" / "runs" / "published.json",
            dataset_id="ml-prod-candidate-v1",
            git_commit="workspace",
            created_by="test",
        )


def test_build_contract_manifest_rejects_missing_training_split(tmp_path: Path) -> None:
    payload = production_manifest()
    payload["splits"]["test"] = []

    with pytest.raises(ValueError, match="missing required training splits"):
        build_contract_manifest(
            payload,
            source_manifest_path=tmp_path / "production" / "manifest.json",
            output_path=tmp_path / "published.json",
            dataset_id="ml-prod-candidate-v1",
            git_commit="workspace",
            created_by="test",
        )


def test_build_contract_manifest_rejects_unresolved_training_labels(tmp_path: Path) -> None:
    payload = production_manifest()
    payload["splits"]["test"].append(
        {
            "sha256": "e" * 64,
            "file_size": 111,
            "label": "needs-review",
            "file_type": "pe",
            "detection_rate": 2.0,
            "tags": "ignored",
        }
    )

    with pytest.raises(ValueError, match="resolved malware/goodware labels"):
        build_contract_manifest(
            payload,
            source_manifest_path=tmp_path / "production" / "manifest.json",
            output_path=tmp_path / "published.json",
            dataset_id="ml-prod-candidate-v1",
            git_commit="workspace",
            created_by="test",
        )
