from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from goodware_dataset_quality_report import build_quality_report


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_goodware_fixture(root: Path, split: str, data: bytes) -> dict:
    digest = sha256(data)
    sample_path = root / split / f"{digest}.bin"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_bytes(data)
    return {
        "sha256": digest,
        "label": "goodware",
        "file_size": len(data),
        "file_type": "pe",
        "source_id": "fixture_goodware",
    }


def test_goodware_quality_report_checks_local_hashes_and_split_counts(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    train_sample = write_goodware_fixture(dataset_root, "train", b"MZ benign train fixture")
    val_sample = write_goodware_fixture(dataset_root, "val", b"MZ benign val fixture")

    manifest_path = dataset_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "created_at": "2026-06-19T00:00:00Z",
                "statistics": {"total_samples": 2},
                "splits": {
                    "train": [train_sample],
                    "val": [val_sample],
                    "test": [],
                },
            }
        ),
        encoding="utf-8",
    )

    report = build_quality_report(manifest_path, dataset_root=dataset_root)

    assert report["passed"] is True
    assert report["summary"]["goodware_samples"] == 2
    assert report["summary"]["goodware_by_split"] == {"train": 1, "validation": 1}
    assert report["summary"]["local_goodware_checked"] == 2
    assert report["issue_summary"] == {"errors": 0, "warnings": 0}


def test_goodware_quality_report_flags_duplicate_hash_and_split_leakage(tmp_path: Path) -> None:
    duplicate_hash = "a" * 64
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-dataset-manifest/v1",
                "kind": "MLDatasetManifest",
                "samples": [
                    {
                        "sample_id": "train-goodware",
                        "sha256": duplicate_hash,
                        "label": "goodware",
                        "source_id": "fixture_goodware",
                        "split": "train",
                        "size_bytes": 10,
                        "storage_ref": "synthetic://fixture/train",
                    },
                    {
                        "sample_id": "test-goodware",
                        "sha256": duplicate_hash,
                        "label": "goodware",
                        "source_id": "fixture_goodware",
                        "split": "test",
                        "size_bytes": 10,
                        "storage_ref": "synthetic://fixture/test",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    report = build_quality_report(manifest_path)

    assert report["passed"] is False
    categories = {issue["category"] for issue in report["issues"]}
    assert {"duplicate_hash", "split_leakage"} <= categories
    assert report["summary"]["duplicate_hash_entries"] == 1


def test_goodware_quality_report_cli_writes_json(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    output_path = tmp_path / "report.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "created_at": "2026-06-19T00:00:00Z",
                "statistics": {"total_samples": 1},
                "splits": {
                    "train": [
                        {
                            "sha256": "b" * 64,
                            "label": "goodware",
                            "file_size": 0,
                        }
                    ],
                    "val": [],
                    "test": [],
                },
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "goodware_dataset_quality_report.py"),
            "--manifest",
            str(manifest_path),
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["summary"]["goodware_samples"] == 1
