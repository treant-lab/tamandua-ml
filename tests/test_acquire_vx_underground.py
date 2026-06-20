from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

from acquire_vx_underground import (
    DOWNLOAD_GUARD_ENV,
    HOLDOUT_ROLE,
    SAFE_OPERATOR_RECHECK_COMMAND,
    VxUndergroundAcquirer,
    main,
)
from validate_ml_contracts import validate_vx_underground_inventory


def test_vx_inventory_parser_extracts_inthewild_archives(tmp_path: Path) -> None:
    html = """
    <html>
      <body>
        <a href="https://mini-01-s3.vx-underground.org/Samples/InTheWild.0161.7z">download</a>
        <span>InTheWild.0160.7z</span>
        <a href="/Samples/InTheWild.0160.7z">InTheWild.0160.7z</a>
      </body>
    </html>
    """
    acquirer = VxUndergroundAcquirer(str(tmp_path))

    archives = acquirer.parse_inventory_html(html, "https://vx-underground.org/Samples/InTheWild%20Collection/Downloadable%20Releases")

    assert [archive.release_id for archive in archives] == ["0161", "0160"]
    assert archives[0].filename == "InTheWild.0161.7z"
    assert archives[0].url == "https://mini-01-s3.vx-underground.org/Samples/InTheWild.0161.7z"
    assert archives[1].url == "https://vx-underground.org/Samples/InTheWild.0160.7z"


def test_vx_inventory_can_be_saved(tmp_path: Path) -> None:
    html = '<a href="/Samples/InTheWild.0001.7z">InTheWild.0001.7z</a>'
    acquirer = VxUndergroundAcquirer(str(tmp_path))
    archives = acquirer.parse_inventory_html(html, "https://vx-underground.org/root/")

    inventory_path = acquirer.save_inventory(archives)
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))

    assert inventory["api_version"] == "tamandua.io/ml-vx-underground-inventory/v1"
    assert inventory["archives"][0]["release_id"] == "0001"
    assert inventory["metadata"]["archive_downloaded"] is False
    assert inventory["metadata"]["holdout_role"] == HOLDOUT_ROLE
    assert inventory["metadata"]["downloads_require_guard_env"] == DOWNLOAD_GUARD_ENV
    assert inventory["metadata"]["operator_next_command"] == SAFE_OPERATOR_RECHECK_COMMAND
    assert "--download" not in inventory["metadata"]["operator_next_command"]
    assert "SECRET" not in inventory["metadata"]["operator_next_command"].upper()
    assert "KEY" not in inventory["metadata"]["operator_next_command"].upper()
    assert inventory["metadata"]["claim_boundary"].startswith("Inventory metadata only")
    assert "train/validation/test splits" in inventory["metadata"]["claim_boundary"]
    validate_vx_underground_inventory(inventory, inventory_path)


def test_vx_download_requires_operator_guard(tmp_path: Path, monkeypatch) -> None:
    output_dir = tmp_path / "vx"
    monkeypatch.delenv(DOWNLOAD_GUARD_ENV, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "acquire_vx_underground.py",
            "--output",
            str(output_dir),
            "--download",
        ],
    )

    assert main() == 2
    assert not output_dir.exists()


def test_vx_download_skips_inventory_records_without_url(tmp_path: Path, monkeypatch) -> None:
    acquirer = VxUndergroundAcquirer(str(tmp_path))
    monkeypatch.setattr(acquirer, "download_archive", lambda archive: (_ for _ in ()).throw(AssertionError("downloaded")))

    records = acquirer.download_archives(
        [
            acquirer.parse_inventory_html("<span>InTheWild.0001.7z</span>")[0],
        ],
        max_archives=1,
    )

    assert records == []


def test_vx_download_skips_unknown_remote_size_when_size_limit_is_set(tmp_path: Path, monkeypatch) -> None:
    acquirer = VxUndergroundAcquirer(str(tmp_path))
    archive = VxUndergroundAcquirer(str(tmp_path)).parse_inventory_html(
        '<a href="https://example.invalid/InTheWild.0002.7z">InTheWild.0002.7z</a>'
    )[0]
    monkeypatch.setattr(acquirer, "_remote_content_length", lambda url: None)
    monkeypatch.setattr(acquirer, "download_archive", lambda archive: (_ for _ in ()).throw(AssertionError("downloaded")))

    records = acquirer.download_archives([archive], max_archives=1, max_archive_mb=1)

    assert records == []
