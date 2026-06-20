#!/usr/bin/env python3
"""
vx-underground InTheWild acquisition helper.

This helper is intentionally conservative:
- Inventory mode is the default and does not download malware archives.
- Downloads require --download and store full .7z archives in quarantine/archive storage.
- No automatic extraction is performed. Extraction and enrichment must happen in a
  separate isolated workflow.

WARNING: The referenced archives contain real malware samples. Only download or
process them in isolated environments that are approved for malware handling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin

try:
    import requests
except ImportError:
    print("Error: requests library required. Install with: pip install requests")
    sys.exit(1)


LISTING_URL = "https://vx-underground.org/Samples/InTheWild%20Collection/Downloadable%20Releases"
USER_AGENT = "TamanduaML-DatasetInventory/1.0"
ARCHIVE_RE = re.compile(r"InTheWild\.(?P<release>\d{4})\.7z", re.IGNORECASE)
DOWNLOAD_GUARD_ENV = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
HOLDOUT_ROLE = "holdout_metadata_only"
SAFE_OPERATOR_RECHECK_COMMAND = (
    "python apps\\tamandua_ml\\scripts\\acquire_vx_underground.py "
    "--output docs\\benchmarks\\runs\\20260604T-vx-inventory-smoke "
    "--inventory-out docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VxArchive:
    """Remote vx-underground archive inventory record."""

    release_id: str
    filename: str
    url: str
    listed_size: str = ""
    listed_modified: str = ""
    source: str = "vx-underground-inthewild"


@dataclass
class VxDownloadRecord:
    """Local archive download record."""

    release_id: str
    filename: str
    url: str
    local_path: str
    sha256: str
    bytes_downloaded: int
    downloaded_at: str
    source: str = "vx-underground-inthewild"


class VxListingParser(HTMLParser):
    """Extract archive names and links from the vx-underground listing page."""

    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.links: list[tuple[str, str]] = []
        self.text_chunks: list[str] = []
        self._current_href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attrs_dict = dict(attrs)
        href = attrs_dict.get("href")
        if href:
            self._current_href = href

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a":
            self._current_href = None

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        self.text_chunks.append(text)
        if self._current_href and ARCHIVE_RE.search(text):
            self.links.append((text, urljoin(self.base_url, self._current_href)))


class VxUndergroundAcquirer:
    """Inventory and optionally download vx-underground InTheWild archives."""

    def __init__(
        self,
        output_dir: str,
        timeout: int = 120,
        chunk_size: int = 1024 * 1024,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.archive_dir = self.output_dir / "archives"
        self.metadata_dir = self.output_dir / "metadata"
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.chunk_size = chunk_size
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def fetch_inventory(self, listing_url: str = LISTING_URL) -> list[VxArchive]:
        logger.info("Fetching vx-underground InTheWild listing: %s", listing_url)
        response = self.session.get(listing_url, timeout=self.timeout)
        response.raise_for_status()
        return self.parse_inventory_html(response.text, listing_url)

    def fetch_inventory_from_file(self, html_path: str, listing_url: str = LISTING_URL) -> list[VxArchive]:
        path = Path(html_path)
        logger.info("Parsing vx-underground InTheWild listing HTML: %s", path)
        html = path.read_text(encoding="utf-8")
        return self.parse_inventory_html(html, listing_url)

    def parse_inventory_html(self, html: str, listing_url: str = LISTING_URL) -> list[VxArchive]:
        parser = VxListingParser(listing_url)
        parser.feed(html)

        archives_by_release: dict[str, VxArchive] = {}

        for filename, url in parser.links:
            match = ARCHIVE_RE.search(filename)
            if not match:
                continue
            release_id = match.group("release")
            archives_by_release[release_id] = VxArchive(
                release_id=release_id,
                filename=match.group(0),
                url=url,
            )

        # Some rendered listings expose file names as text and the download URL
        # as a following anchor with sparse text. Pair nearby filename/link tokens
        # as a fallback when anchor text extraction does not catch all rows.
        archives_by_release.update(self._fallback_extract_from_text(parser.text_chunks, html, listing_url))

        archives = sorted(archives_by_release.values(), key=lambda item: item.release_id, reverse=True)
        logger.info("Found %s vx-underground InTheWild archives", len(archives))
        return archives

    def save_inventory(self, archives: list[VxArchive], path: Path | None = None) -> Path:
        output_path = path or self.metadata_dir / "vx_inthewild_inventory.json"
        payload = {
            "api_version": "tamandua.io/ml-vx-underground-inventory/v1",
            "kind": "VxUndergroundInTheWildInventory",
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "listing_url": LISTING_URL,
                "archive_downloaded": False,
                "inventory_role": "holdout_candidate",
                "holdout_role": HOLDOUT_ROLE,
                "used_in_training": False,
                "raw_archives_in_repo": False,
                "archive_extraction_performed": False,
                "endpoint_exposed": False,
                "downloads_require_guard_env": DOWNLOAD_GUARD_ENV,
                "operator_next_command": SAFE_OPERATOR_RECHECK_COMMAND,
                "claim_boundary": (
                    "Inventory metadata only. It does not download, extract, execute, classify, "
                    "or train on malware samples, and VX samples are not included in "
                    "train/validation/test splits."
                ),
            },
            "archives": [asdict(archive) for archive in archives],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved inventory: %s", output_path)
        return output_path

    def download_archives(
        self,
        archives: Iterable[VxArchive],
        *,
        max_archives: int,
        max_archive_mb: float | None = None,
    ) -> list[VxDownloadRecord]:
        records: list[VxDownloadRecord] = []
        for archive in list(archives)[:max_archives]:
            if not archive.url:
                logger.warning("Skipping %s: inventory record has no download URL", archive.filename)
                continue

            if max_archive_mb is not None:
                content_length = self._remote_content_length(archive.url)
                if content_length is None:
                    logger.warning(
                        "Skipping %s: remote size is unknown while --max-archive-mb is set",
                        archive.filename,
                    )
                    continue
                if content_length > max_archive_mb * 1024 * 1024:
                    logger.warning(
                        "Skipping %s: remote size %.2f MB exceeds limit %.2f MB",
                        archive.filename,
                        content_length / 1024 / 1024,
                        max_archive_mb,
                    )
                    continue

            records.append(self.download_archive(archive))
            time.sleep(1)

        self._save_download_records(records)
        return records

    def download_archive(self, archive: VxArchive) -> VxDownloadRecord:
        output_path = self.archive_dir / archive.filename
        tmp_path = output_path.with_suffix(output_path.suffix + ".part")

        if output_path.exists():
            logger.info("Archive already exists, hashing: %s", output_path)
            sha256, size = hash_file(output_path)
            return VxDownloadRecord(
                release_id=archive.release_id,
                filename=archive.filename,
                url=archive.url,
                local_path=str(output_path),
                sha256=sha256,
                bytes_downloaded=size,
                downloaded_at=datetime.now(timezone.utc).isoformat(),
            )

        logger.warning("Downloading real malware archive: %s", archive.url)
        sha256 = hashlib.sha256()
        bytes_downloaded = 0

        with self.session.get(archive.url, stream=True, timeout=self.timeout) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=self.chunk_size):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    sha256.update(chunk)
                    bytes_downloaded += len(chunk)

        tmp_path.replace(output_path)
        return VxDownloadRecord(
            release_id=archive.release_id,
            filename=archive.filename,
            url=archive.url,
            local_path=str(output_path),
            sha256=sha256.hexdigest(),
            bytes_downloaded=bytes_downloaded,
            downloaded_at=datetime.now(timezone.utc).isoformat(),
        )

    def _remote_content_length(self, url: str) -> int | None:
        try:
            response = self.session.head(url, timeout=self.timeout, allow_redirects=True)
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("HEAD failed for %s: %s", url, exc)
            return None

        value = response.headers.get("Content-Length")
        if not value:
            return None
        try:
            return int(value)
        except ValueError:
            return None

    def _save_download_records(self, records: list[VxDownloadRecord]) -> None:
        path = self.metadata_dir / "vx_inthewild_downloads.json"
        payload = {
            "api_version": "tamandua.io/ml-vx-underground-downloads/v1",
            "kind": "VxUndergroundInTheWildDownloads",
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "claim_boundary": "Archive download manifest only. Extraction and enrichment are separate isolated steps.",
            },
            "downloads": [asdict(record) for record in records],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved download records: %s", path)

    def _fallback_extract_from_text(
        self,
        text_chunks: list[str],
        html: str,
        listing_url: str,
    ) -> dict[str, VxArchive]:
        archives: dict[str, VxArchive] = {}
        urls = re.findall(r'href="([^"]+InTheWild\.(\d{4})\.7z[^"]*)"', html, flags=re.IGNORECASE)
        for href, release_id in urls:
            filename = f"InTheWild.{release_id}.7z"
            archives[release_id] = VxArchive(
                release_id=release_id,
                filename=filename,
                url=urljoin(listing_url, href),
            )

        # Keep a text-only fallback so inventories still reveal filenames if a
        # future frontend strips hrefs from static HTML snapshots.
        for chunk in text_chunks:
            match = ARCHIVE_RE.search(chunk)
            if not match:
                continue
            release_id = match.group("release")
            archives.setdefault(
                release_id,
                VxArchive(
                    release_id=release_id,
                    filename=match.group(0),
                    url="",
                ),
            )
        return archives


def hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory or download vx-underground InTheWild archives")
    parser.add_argument("--output", required=True, help="Output root for inventory and optional archives")
    parser.add_argument("--listing-url", default=LISTING_URL, help="vx-underground listing URL")
    parser.add_argument(
        "--listing-html",
        default=None,
        help="Parse a local HTML copy of the listing instead of fetching the URL",
    )
    parser.add_argument("--inventory-out", default=None, help="Optional inventory JSON output path")
    parser.add_argument(
        "--download",
        action="store_true",
        help=f"Download archives. Requires {DOWNLOAD_GUARD_ENV}=1. Default is inventory only.",
    )
    parser.add_argument("--max-archives", type=int, default=1, help="Maximum archives to download when --download is set")
    parser.add_argument(
        "--max-archive-mb",
        type=float,
        default=None,
        help="Skip downloads whose remote Content-Length exceeds this many MB",
    )
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout in seconds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.download and os.environ.get(DOWNLOAD_GUARD_ENV) != "1":
        logger.error(
            "--download requires %s=1 in an isolated malware lab. "
            "Inventory-only mode does not require this guard.",
            DOWNLOAD_GUARD_ENV,
        )
        return 2

    if args.download and args.max_archives < 1:
        logger.error("--max-archives must be >= 1 when --download is set")
        return 2

    acquirer = VxUndergroundAcquirer(args.output, timeout=args.timeout)
    try:
        if args.listing_html:
            archives = acquirer.fetch_inventory_from_file(args.listing_html, args.listing_url)
        else:
            archives = acquirer.fetch_inventory(args.listing_url)
    except requests.HTTPError as exc:
        logger.error("Failed to fetch listing: %s", exc)
        logger.error("If the site blocks automated requests, save the page HTML and rerun with --listing-html")
        return 1

    inventory_path = Path(args.inventory_out) if args.inventory_out else None
    acquirer.save_inventory(archives, inventory_path)

    if not args.download:
        logger.info("Inventory-only mode complete. Pass --download to fetch archives.")
        return 0

    records = acquirer.download_archives(
        archives,
        max_archives=args.max_archives,
        max_archive_mb=args.max_archive_mb,
    )
    logger.info("Downloaded %s archive(s)", len(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
