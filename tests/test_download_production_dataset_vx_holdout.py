from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import download_production_dataset as production_dataset  # noqa: E402
from download_production_dataset import ProductionDatasetPipeline


def vx_inventory_payload() -> dict:
    return {
        "api_version": "tamandua.io/ml-vx-underground-inventory/v1",
        "kind": "VxUndergroundInTheWildInventory",
        "metadata": {
            "created_at": "2026-06-04T19:02:00Z",
            "listing_url": "https://vx-underground.org/Samples/InTheWild%20Collection/Downloadable%20Releases",
            "archive_downloaded": False,
            "inventory_role": "holdout_candidate",
            "used_in_training": False,
            "raw_archives_in_repo": False,
            "archive_extraction_performed": False,
            "endpoint_exposed": False,
            "claim_boundary": (
                "Inventory metadata only. It does not download, extract, execute, classify, "
                "or train on malware samples."
            ),
        },
        "archives": [
            {
                "release_id": "0161",
                "filename": "InTheWild.0161.7z",
                "url": "https://example.invalid/InTheWild.0161.7z",
                "listed_size": "33,461.54 MB",
                "listed_modified": "2025/04/23",
                "source": "vx-underground-inthewild-browser-observed",
            }
        ],
    }


def test_vx_inventory_is_holdout_metadata_only(tmp_path: Path) -> None:
    inventory_path = tmp_path / "vx_inventory.json"
    inventory_path.write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")

    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=2,
        skip_vt_validation=True,
        vx_inventory=str(inventory_path),
    )

    holdout_sources = pipeline._build_holdout_sources()

    assert holdout_sources == [
        {
            "source_id": "vx-underground-inthewild",
            "role": "holdout_candidate",
            "manifest_ref": str(inventory_path),
            "used_in_training": False,
            "claim_boundary": (
                "Metadata reference only. VX Underground samples are not included in "
                "train/validation/test splits until extraction, dedup, enrichment, and "
                "approval gates pass."
            ),
            "archive_count": 1,
            "api_version": "tamandua.io/ml-vx-underground-inventory/v1",
        }
    ]


def test_production_acquisition_dry_run_does_not_claim_dataset(tmp_path: Path) -> None:
    inventory_path = tmp_path / "vx_inventory.json"
    inventory_path.write_text(json.dumps(vx_inventory_payload()), encoding="utf-8")
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=4,
        skip_vt_validation=True,
        vx_inventory=str(inventory_path),
        resume=True,
    )

    dry_run = pipeline.build_dry_run_plan()

    assert dry_run["kind"] == "MLProductionAcquisitionDryRun"
    assert dry_run["safety_gates"]["downloads_raw_malware"] is False
    assert dry_run["safety_gates"]["collects_goodware"] is False
    assert dry_run["configuration"]["samples_per_class"] == 4
    assert dry_run["configuration"]["resume"] is True
    assert dry_run["holdout_sources"][0]["used_in_training"] is False
    assert dry_run["vx_policy"] == {
        "vx_inventory_ref": str(inventory_path),
        "vx_inventory_metadata_only": True,
        "vx_samples_in_training_splits": False,
        "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "vx_archive_download_guard_must_be_unset": True,
        "operator_note": (
            "Wave 1 dry-run may validate VX inventory metadata as holdout_candidate "
            "context only. VX archive downloads require a separate approved run and "
            "must not be enabled here."
        ),
    }
    assert "--resume" in dry_run["next_real_command"]
    assert "--yes" in dry_run["next_real_command"]
    assert f"--vx-inventory {inventory_path}" in dry_run["next_real_command"]
    assert "Dry-run plan only" in dry_run["metadata"]["claim_boundary"]
    assert not (tmp_path / "production" / "manifest.json").exists()


def test_production_acquisition_dry_run_rejects_weak_vx_inventory(tmp_path: Path) -> None:
    inventory_path = tmp_path / "vx_inventory.json"
    payload = vx_inventory_payload()
    payload["metadata"]["used_in_training"] = True
    inventory_path.write_text(json.dumps(payload), encoding="utf-8")
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=4,
        skip_vt_validation=True,
        vx_inventory=str(inventory_path),
        resume=True,
    )

    try:
        pipeline.build_dry_run_plan()
    except ValueError as exc:
        assert "metadata.used_in_training" in str(exc)
    else:
        raise AssertionError("expected weak VX inventory to be rejected")


def test_production_acquisition_dry_run_can_be_written(tmp_path: Path) -> None:
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=4,
        skip_vt_validation=True,
        resume=True,
    )

    output_path = pipeline.write_dry_run_plan(str(tmp_path / "dry_run.json"))
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["api_version"] == "tamandua.io/ml-production-acquisition-dry-run/v1"
    assert payload["configuration"]["resume"] is True
    assert payload["vx_policy"]["vx_inventory_ref"] is None
    assert payload["vx_policy"]["vx_inventory_metadata_only"] is False
    assert payload["vx_policy"]["vx_archive_download_guard_must_be_unset"] is True
    assert "--resume" in payload["next_real_command"]
    assert "--yes" in payload["next_real_command"]
    assert payload["planned_phases"][0]["executed_in_dry_run"] is False


def test_production_acquisition_dry_run_records_virusshare_fallback_without_contact(tmp_path: Path, monkeypatch) -> None:
    def fail_if_contacted(*args, **kwargs):
        raise AssertionError("VirusShare should not be contacted by dry-run")

    monkeypatch.setattr(production_dataset, "VirusShareAcquirer", fail_if_contacted)
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=4,
        skip_vt_validation=True,
        resume=True,
        use_virusshare_fallback=True,
        virusshare_api_key="test-redacted",
        virusshare_archive_range=("00400", "00401"),
        virusshare_count_per_archive=250,
    )

    dry_run = pipeline.build_dry_run_plan()
    virusshare_phase = next(phase for phase in dry_run["planned_phases"] if phase["name"] == "virusshare_fallback_acquisition")

    assert dry_run["configuration"]["use_virusshare_fallback"] is True
    assert dry_run["configuration"]["virusshare_api_key_env"] == "VIRUSSHARE_API_KEY"
    assert dry_run["configuration"]["virusshare_api_key_present"] is True
    assert dry_run["configuration"]["virusshare_archive_range"] == ["00400", "00401"]
    assert virusshare_phase["enabled"] is True
    assert virusshare_phase["executed_in_dry_run"] is False
    assert virusshare_phase["will_download_in_real_run"] is True
    assert "--use-virusshare-fallback" in dry_run["next_real_command"]
    assert "--virusshare-archive-range 00400 00401" in dry_run["next_real_command"]
    assert "--virusshare-count-per-archive 250" in dry_run["next_real_command"]
    assert not (tmp_path / "production" / "manifest.json").exists()


def test_virusshare_fallback_normalizes_samples_as_malware(tmp_path: Path, monkeypatch) -> None:
    class FakeVirusShareAcquirer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def acquire_from_archive_range(self, **kwargs):
            return [
                SimpleNamespace(
                    sha256="a" * 64,
                    sha1="b" * 40,
                    md5="c" * 32,
                    file_size=123,
                    archive_number="00400",
                    download_time="2026-06-19T00:00:00Z",
                )
            ]

    monkeypatch.setattr(production_dataset, "VirusShareAcquirer", FakeVirusShareAcquirer)
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=1,
        skip_vt_validation=True,
        use_virusshare_fallback=True,
        virusshare_api_key="test-redacted",
        virusshare_archive_range=("00400", "00400"),
    )

    samples = pipeline._acquire_virusshare_fallback(remaining=1)

    assert len(samples) == 1
    assert samples[0].sha256 == "a" * 64
    assert samples[0].signature == "virusshare_unknown"
    assert "virusshare" in samples[0].tags
    assert samples[0].intelligence["source"] == "virusshare"


def test_manifest_generation_preserves_virusshare_source(tmp_path: Path) -> None:
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=1,
        skip_vt_validation=True,
    )
    malware = SimpleNamespace(
        sha256="a" * 64,
        file_size=123,
        file_type="unknown",
        signature="virusshare_unknown",
        tags=["virusshare", "archive_00400"],
        detection_rate=0.0,
        intelligence={"source": "virusshare", "archive_number": "00400"},
    )
    goodware = SimpleNamespace(
        sha256="b" * 64,
        file_size=456,
        file_type="pe",
        is_signed=True,
        signer="Example",
    )

    pipeline.phase5_generate_manifest({"train": [malware, goodware], "val": [], "test": []})

    manifest = json.loads((tmp_path / "production" / "manifest.json").read_text(encoding="utf-8"))
    malware_entry = manifest["splits"]["train"][0]
    assert malware_entry["source"] == "virusshare"
    assert malware_entry["source_archive"] == "00400"


def test_production_pipeline_refuses_partial_manifest(tmp_path: Path) -> None:
    pipeline = ProductionDatasetPipeline(
        output_dir=str(tmp_path / "production"),
        samples_per_class=2,
        skip_vt_validation=True,
        resume=True,
    )
    goodware = [
        SimpleNamespace(sha256="g1", tags=[], file_size=1, is_signed=False, signer=None),
        SimpleNamespace(sha256="g2", tags=[], file_size=1, is_signed=False, signer=None),
    ]

    try:
        pipeline.phase4_create_splits(malware_metadata=[], goodware_metadata=goodware)
    except production_dataset.ProductionDatasetQualityError as exc:
        assert "Refusing to publish a zero or partial manifest" in str(exc)
    else:
        raise AssertionError("expected partial dataset to be refused")

    assert not (tmp_path / "production" / "manifest.json").exists()


def test_main_refuses_real_acquisition_without_guard(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_production_dataset.py",
            "--output",
            str(tmp_path / "production"),
            "--samples-per-class",
            "1",
            "--skip-vt-validation",
            "--yes",
        ],
    )

    try:
        production_dataset.main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected missing acquisition guard to abort")

    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in capsys.readouterr().err


def test_main_with_guard_and_yes_invokes_pipeline_without_prompt(monkeypatch, tmp_path: Path) -> None:
    calls: list[dict] = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def run(self) -> None:
            calls.append({"run": True})

    monkeypatch.setenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", "1")
    monkeypatch.setattr(production_dataset, "ProductionDatasetPipeline", FakePipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_production_dataset.py",
            "--output",
            str(tmp_path / "production"),
            "--samples-per-class",
            "1",
            "--skip-vt-validation",
            "--use-virusshare-fallback",
            "--virusshare-archive-range",
            "00400",
            "00401",
            "--virusshare-count-per-archive",
            "250",
            "--yes",
        ],
    )

    production_dataset.main()

    assert calls[0]["output_dir"] == str(tmp_path / "production")
    assert calls[0]["samples_per_class"] == 1
    assert calls[0]["use_virusshare_fallback"] is True
    assert calls[0]["virusshare_archive_range"] == ("00400", "00401")
    assert calls[0]["virusshare_count_per_archive"] == 250
    assert calls[-1] == {"run": True}
