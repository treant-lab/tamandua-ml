#!/usr/bin/env python3
"""
Acquires training data from public malware repositories:
1. MalwareBazaar (abuse.ch) - Recent malware samples with family labels
2. Clean software from known-good sources (system binaries, Python packages)

Downloads samples, validates them, extracts metadata, and organizes
into a labeled training directory structure.

Usage:
    # Download recent malware from MalwareBazaar
    python scripts/acquire_dataset.py --malware --days 30 --limit 5000

    # Collect clean system binaries
    python scripts/acquire_dataset.py --clean --count 5000

    # Full acquisition (both)
    python scripts/acquire_dataset.py --all --output data/training

    # Incremental update
    python scripts/acquire_dataset.py --all --incremental
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

try:
    import requests
except ImportError:
    requests = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# MalwareBazaar API base URL
MALWAREBAZAAR_API = "https://mb-api.abuse.ch/api/v1/"

# Default rate limit: 1 request per second
RATE_LIMIT_DELAY = 1.0


class DatasetAcquisition:
    """
    Acquires and organizes training data for Malware-SMELL.

    Sources:
    - MalwareBazaar (abuse.ch): Recent tagged malware samples via public API
    - Clean software: Known-good executables from the local system or packages
    """

    def __init__(
        self,
        output_dir: str = "data/training",
        rate_limit: float = RATE_LIMIT_DELAY,
    ):
        self.output_dir = Path(output_dir)
        self.rate_limit = rate_limit
        self.manifest_path = self.output_dir / "manifest.json"
        self.manifest: Dict[str, Any] = self._load_manifest()
        self._last_request_time = 0.0

        # Create directory structure
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "malware").mkdir(exist_ok=True)
        (self.output_dir / "clean").mkdir(exist_ok=True)

    def _load_manifest(self) -> Dict[str, Any]:
        """Load existing manifest or create a new one."""
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass

        return {
            "created": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "samples": {},
            "stats": {
                "total_malware": 0,
                "total_clean": 0,
                "families": {},
                "sources": {},
            },
        }

    def _save_manifest(self) -> None:
        """Save manifest to disk."""
        self.manifest["last_updated"] = datetime.now().isoformat()

        # Recalculate stats
        samples = self.manifest["samples"]
        malware_count = sum(1 for s in samples.values() if s.get("label") == 1)
        clean_count = sum(1 for s in samples.values() if s.get("label") == 0)

        families: Dict[str, int] = {}
        sources: Dict[str, int] = {}
        for s in samples.values():
            family = s.get("family", "")
            source = s.get("source", "")
            if family:
                families[family] = families.get(family, 0) + 1
            if source:
                sources[source] = sources.get(source, 0) + 1

        self.manifest["stats"] = {
            "total_malware": malware_count,
            "total_clean": clean_count,
            "total_samples": len(samples),
            "families": dict(sorted(families.items(), key=lambda x: -x[1])[:50]),
            "sources": sources,
        }

        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)

    def _rate_limit_wait(self) -> None:
        """Enforce rate limiting between API requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request_time = time.time()

    def _sha256_file(self, filepath: str) -> str:
        """Calculate SHA256 hash of a file."""
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest().lower()

    def _sha256_bytes(self, data: bytes) -> str:
        """Calculate SHA256 hash of bytes."""
        return hashlib.sha256(data).hexdigest().lower()

    def _sample_exists(self, sha256: str) -> bool:
        """Check if a sample already exists in the manifest."""
        return sha256 in self.manifest["samples"]

    def _add_to_manifest(
        self,
        sha256: str,
        label: int,
        family: str = "",
        source: str = "",
        file_type: str = "",
        file_size: int = 0,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
    ) -> None:
        """Add a sample entry to the manifest."""
        self.manifest["samples"][sha256] = {
            "sha256": sha256,
            "label": label,
            "family": family,
            "source": source,
            "file_type": file_type,
            "file_size": file_size,
            "tags": tags or [],
            "download_date": datetime.now().isoformat(),
            "metadata": metadata or {},
        }

    # ------------------------------------------------------------------
    # MalwareBazaar acquisition
    # ------------------------------------------------------------------

    def download_malwarebazaar_recent(
        self,
        days: int = 30,
        limit: int = 5000,
    ) -> int:
        """
        Download recent tagged samples from MalwareBazaar.

        Uses the public MalwareBazaar API to fetch recently reported
        malware samples. Only samples with family labels are included.

        Args:
            days: Number of days to look back
            limit: Maximum samples to download

        Returns:
            Number of new samples downloaded
        """
        if requests is None:
            logger.error("requests library required: pip install requests")
            return 0

        logger.info(
            "Fetching recent malware from MalwareBazaar",
            extra={"days": days, "limit": limit},
        )

        downloaded = 0
        page = 0

        while downloaded < limit:
            self._rate_limit_wait()

            try:
                # Query recent entries
                response = requests.post(
                    MALWAREBAZAAR_API,
                    data={"query": "get_recent", "selector": "time"},
                    timeout=30,
                )
                response.raise_for_status()
                result = response.json()

                if result.get("query_status") != "ok":
                    logger.warning(
                        "MalwareBazaar query failed: %s",
                        result.get("query_status"),
                    )
                    break

                entries = result.get("data", [])
                if not entries:
                    logger.info("No more entries from MalwareBazaar")
                    break

                for entry in entries:
                    if downloaded >= limit:
                        break

                    sha256 = entry.get("sha256_hash", "").lower()
                    if not sha256 or self._sample_exists(sha256):
                        continue

                    # Only include samples with family labels
                    family = (
                        entry.get("signature")
                        or entry.get("vx_family", "")
                        or ""
                    )
                    tags = entry.get("tags") or []
                    file_type = entry.get("file_type", "")

                    # Check age
                    first_seen = entry.get("first_seen", "")
                    if first_seen:
                        try:
                            seen_date = datetime.fromisoformat(
                                first_seen.replace("Z", "+00:00").split("+")[0]
                            )
                            if (datetime.now() - seen_date).days > days:
                                continue
                        except (ValueError, TypeError):
                            pass

                    # Download the sample
                    sample_data = self._download_malwarebazaar_sample(sha256)
                    if sample_data is None:
                        continue

                    # Save to disk
                    if family:
                        family_dir = self.output_dir / "malware" / family
                    else:
                        family_dir = self.output_dir / "malware" / "unknown"
                    family_dir.mkdir(parents=True, exist_ok=True)

                    sample_path = family_dir / f"{sha256}.bin"
                    with open(sample_path, "wb") as f:
                        f.write(sample_data)

                    self._add_to_manifest(
                        sha256=sha256,
                        label=1,
                        family=family,
                        source="malwarebazaar",
                        file_type=file_type,
                        file_size=len(sample_data),
                        tags=tags if isinstance(tags, list) else [tags],
                        metadata={
                            "first_seen": first_seen,
                            "reporter": entry.get("reporter", ""),
                            "delivery_method": entry.get("delivery_method", ""),
                        },
                    )

                    downloaded += 1

                    if downloaded % 50 == 0:
                        logger.info(
                            "Downloaded %d/%d malware samples", downloaded, limit
                        )
                        self._save_manifest()

                page += 1

            except requests.RequestException as e:
                logger.error("MalwareBazaar request failed: %s", e)
                time.sleep(5)
                continue

            except Exception as e:
                logger.error("Unexpected error: %s", e)
                break

        self._save_manifest()
        logger.info("Downloaded %d malware samples from MalwareBazaar", downloaded)
        return downloaded

    def _download_malwarebazaar_sample(self, sha256: str) -> Optional[bytes]:
        """
        Download a single sample from MalwareBazaar.

        Returns the raw binary data or None on failure.
        """
        if requests is None:
            return None

        self._rate_limit_wait()

        try:
            response = requests.post(
                MALWAREBAZAAR_API,
                data={"query": "get_file", "sha256_hash": sha256},
                timeout=60,
            )

            if response.status_code != 200:
                return None

            # MalwareBazaar returns a ZIP with password "infected"
            content = response.content

            # Check if it is a ZIP file
            if content[:2] == b"PK":
                import io
                import zipfile

                try:
                    with zipfile.ZipFile(io.BytesIO(content)) as zf:
                        names = zf.namelist()
                        if names:
                            return zf.read(names[0], pwd=b"infected")
                except (zipfile.BadZipFile, RuntimeError):
                    pass

            # If not a ZIP, return raw content
            return content if len(content) > 100 else None

        except requests.RequestException:
            return None

    def download_malwarebazaar_by_tag(
        self,
        tag: str,
        limit: int = 1000,
    ) -> int:
        """
        Download samples by tag from MalwareBazaar.

        Args:
            tag: Tag to search for (e.g., "Emotet", "AgentTesla")
            limit: Maximum samples to download

        Returns:
            Number of new samples downloaded
        """
        if requests is None:
            logger.error("requests library required")
            return 0

        logger.info("Fetching samples tagged '%s' from MalwareBazaar", tag)

        self._rate_limit_wait()

        try:
            response = requests.post(
                MALWAREBAZAAR_API,
                data={"query": "get_taginfo", "tag": tag, "limit": min(limit, 1000)},
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()

            if result.get("query_status") != "ok":
                logger.warning("Tag query failed: %s", result.get("query_status"))
                return 0

            entries = result.get("data", [])
            downloaded = 0

            for entry in entries:
                if downloaded >= limit:
                    break

                sha256 = entry.get("sha256_hash", "").lower()
                if not sha256 or self._sample_exists(sha256):
                    continue

                family = entry.get("signature") or entry.get("vx_family", "") or tag
                sample_data = self._download_malwarebazaar_sample(sha256)
                if sample_data is None:
                    continue

                family_dir = self.output_dir / "malware" / family
                family_dir.mkdir(parents=True, exist_ok=True)

                sample_path = family_dir / f"{sha256}.bin"
                with open(sample_path, "wb") as f:
                    f.write(sample_data)

                self._add_to_manifest(
                    sha256=sha256,
                    label=1,
                    family=family,
                    source="malwarebazaar",
                    file_type=entry.get("file_type", ""),
                    file_size=len(sample_data),
                    tags=entry.get("tags") or [tag],
                )

                downloaded += 1

            self._save_manifest()
            logger.info("Downloaded %d samples for tag '%s'", downloaded, tag)
            return downloaded

        except requests.RequestException as e:
            logger.error("Tag query request failed: %s", e)
            return 0

    # ------------------------------------------------------------------
    # Clean software acquisition
    # ------------------------------------------------------------------

    def download_clean_samples(self, count: int = 5000) -> int:
        """
        Collect known-good executables from trusted sources.

        Strategy:
        1. Copy system binaries (Windows: System32, Linux: /usr/bin)
        2. Copy binaries from Python installation
        3. Copy libraries from system paths

        Args:
            count: Target number of clean samples

        Returns:
            Number of clean samples collected
        """
        logger.info("Collecting clean samples (target: %d)", count)

        collected = 0

        # Collect from system directories
        system_dirs = self._get_system_binary_dirs()
        for dir_path in system_dirs:
            if collected >= count:
                break
            collected += self._collect_binaries_from_dir(
                dir_path, count - collected
            )

        # Collect from Python installation
        python_dirs = self._get_python_binary_dirs()
        for dir_path in python_dirs:
            if collected >= count:
                break
            collected += self._collect_binaries_from_dir(
                dir_path, count - collected
            )

        self._save_manifest()
        logger.info("Collected %d clean samples", collected)
        return collected

    def _get_system_binary_dirs(self) -> List[str]:
        """Get platform-specific directories containing known-good binaries."""
        system = platform.system()

        if system == "Windows":
            sys32 = os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32")
            return [
                sys32,
                os.path.join(sys32, "drivers"),
                os.path.join(
                    os.environ.get("ProgramFiles", "C:\\Program Files"),
                    "Common Files",
                ),
            ]
        elif system == "Linux":
            return [
                "/usr/bin",
                "/usr/sbin",
                "/usr/lib",
                "/usr/lib64",
                "/bin",
                "/sbin",
            ]
        elif system == "Darwin":
            return [
                "/usr/bin",
                "/usr/sbin",
                "/usr/lib",
                "/Applications/Utilities",
            ]
        return []

    def _get_python_binary_dirs(self) -> List[str]:
        """Get Python installation directories with binaries."""
        dirs = []
        python_dir = os.path.dirname(sys.executable)
        dirs.append(python_dir)

        # DLLs directory on Windows
        dlls_dir = os.path.join(python_dir, "DLLs")
        if os.path.exists(dlls_dir):
            dirs.append(dlls_dir)

        # site-packages may contain .pyd / .so files
        try:
            import site

            for sp in site.getsitepackages():
                if os.path.exists(sp):
                    dirs.append(sp)
        except AttributeError:
            pass

        return dirs

    def _collect_binaries_from_dir(
        self, directory: str, max_count: int
    ) -> int:
        """
        Collect binary files from a directory.

        Only includes PE, ELF, and Mach-O files.

        Returns:
            Number of files collected
        """
        if not os.path.isdir(directory):
            return 0

        collected = 0
        binary_extensions = {
            ".exe", ".dll", ".sys", ".ocx", ".drv",  # Windows
            ".so", ".o",                                # Linux
            ".dylib",                                   # macOS
            ".pyd",                                     # Python native
        }

        try:
            entries = list(os.scandir(directory))
        except PermissionError:
            return 0

        for entry in entries:
            if collected >= max_count:
                break

            try:
                if not entry.is_file():
                    continue

                # Check extension
                _, ext = os.path.splitext(entry.name)
                if ext.lower() not in binary_extensions:
                    # Also check magic bytes for files without extension
                    if ext:
                        continue

                # Skip very small or very large files
                stat = entry.stat()
                if stat.st_size < 1024 or stat.st_size > 50 * 1024 * 1024:
                    continue

                # Validate it is actually a binary
                with open(entry.path, "rb") as f:
                    magic = f.read(4)

                if not self._is_binary_magic(magic):
                    continue

                sha256 = self._sha256_file(entry.path)
                if self._sample_exists(sha256):
                    continue

                # Copy to clean directory
                dest = self.output_dir / "clean" / f"{sha256}.bin"
                if not dest.exists():
                    shutil.copy2(entry.path, dest)

                self._add_to_manifest(
                    sha256=sha256,
                    label=0,
                    family="",
                    source=f"system:{directory}",
                    file_type=self._detect_file_type(magic),
                    file_size=stat.st_size,
                    metadata={"original_name": entry.name, "original_path": entry.path},
                )

                collected += 1

            except (PermissionError, OSError):
                continue

        return collected

    def _is_binary_magic(self, magic: bytes) -> bool:
        """Check if file has a recognized binary magic number."""
        if len(magic) < 2:
            return False

        # PE (MZ header)
        if magic[:2] == b"MZ":
            return True
        # ELF
        if magic[:4] == b"\x7fELF":
            return True
        # Mach-O
        if magic[:4] in (
            b"\xfe\xed\xfa\xce",
            b"\xfe\xed\xfa\xcf",
            b"\xce\xfa\xed\xfe",
            b"\xcf\xfa\xed\xfe",
        ):
            return True
        return False

    def _detect_file_type(self, magic: bytes) -> str:
        """Detect file type from magic bytes."""
        if len(magic) < 2:
            return "unknown"
        if magic[:2] == b"MZ":
            return "pe"
        if magic[:4] == b"\x7fELF":
            return "elf"
        if magic[:4] in (
            b"\xfe\xed\xfa\xce",
            b"\xfe\xed\xfa\xcf",
            b"\xce\xfa\xed\xfe",
            b"\xcf\xfa\xed\xfe",
        ):
            return "macho"
        return "unknown"

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Get current dataset statistics."""
        return self.manifest.get("stats", {})

    def print_stats(self) -> None:
        """Print dataset statistics."""
        stats = self.get_stats()
        print("\n" + "=" * 60)
        print("Dataset Acquisition Statistics")
        print("=" * 60)
        print(f"  Output directory: {self.output_dir}")
        print(f"  Total samples:    {stats.get('total_samples', 0)}")
        print(f"  Malware:          {stats.get('total_malware', 0)}")
        print(f"  Clean:            {stats.get('total_clean', 0)}")

        families = stats.get("families", {})
        if families:
            print(f"  Families:         {len(families)}")
            print("  Top 10 families:")
            for family, count in list(families.items())[:10]:
                print(f"    - {family}: {count}")

        sources = stats.get("sources", {})
        if sources:
            print("  Sources:")
            for source, count in sources.items():
                print(f"    - {source}: {count}")

        print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Acquire training data for Malware-SMELL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download malware from MalwareBazaar (last 30 days)
    python scripts/acquire_dataset.py --malware --days 30 --limit 5000

    # Collect clean samples from system
    python scripts/acquire_dataset.py --clean --count 5000

    # Download specific malware families
    python scripts/acquire_dataset.py --tag Emotet --tag AgentTesla

    # Full acquisition
    python scripts/acquire_dataset.py --all --output data/training

    # Show current stats
    python scripts/acquire_dataset.py --stats
        """,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/training",
        help="Output directory for training data",
    )
    parser.add_argument(
        "--malware",
        action="store_true",
        help="Download malware from MalwareBazaar",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Collect clean samples from system",
    )
    parser.add_argument("--all", action="store_true", help="Download both malware and clean")
    parser.add_argument("--days", type=int, default=30, help="Days to look back for malware")
    parser.add_argument("--limit", type=int, default=5000, help="Max malware samples")
    parser.add_argument("--count", type=int, default=5000, help="Target clean samples")
    parser.add_argument(
        "--tag",
        type=str,
        action="append",
        help="Download by MalwareBazaar tag (repeatable)",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Skip already downloaded samples",
    )
    parser.add_argument("--stats", action="store_true", help="Show current dataset stats")
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=RATE_LIMIT_DELAY,
        help="Seconds between API requests",
    )

    args = parser.parse_args()

    acquirer = DatasetAcquisition(
        output_dir=args.output,
        rate_limit=args.rate_limit,
    )

    if args.stats:
        acquirer.print_stats()
        return

    if args.tag:
        for tag in args.tag:
            acquirer.download_malwarebazaar_by_tag(tag, limit=args.limit)

    if args.malware or args.all:
        acquirer.download_malwarebazaar_recent(days=args.days, limit=args.limit)

    if args.clean or args.all:
        acquirer.download_clean_samples(count=args.count)

    acquirer.print_stats()


if __name__ == "__main__":
    main()
