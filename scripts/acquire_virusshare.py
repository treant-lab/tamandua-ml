#!/usr/bin/env python3
"""
VirusShare Data Acquisition Script.

Downloads malware samples from VirusShare.com.
Requires a VirusShare account and API key.

WARNING: This script downloads real malware samples.
Only run in isolated/sandbox environments.

Usage:
    # Download samples from a specific torrent/archive
    python acquire_virusshare.py --output data/malware --api-key YOUR_KEY --archive 00000 --count 1000

    # Download from multiple archives
    python acquire_virusshare.py --output data/malware --api-key YOUR_KEY --archive-range 00400 00410
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field

try:
    import requests
except ImportError:
    print("Error: requests library required. Install with: pip install requests")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)

# VirusShare API configuration
VIRUSSHARE_API_BASE = "https://virusshare.com/apiv2"
VIRUSSHARE_DOWNLOAD_BASE = "https://virusshare.com/apiv2/file"

# Rate limiting (VirusShare has strict limits)
REQUESTS_PER_MINUTE = 20
REQUEST_DELAY = 60.0 / REQUESTS_PER_MINUTE


@dataclass
class VirusSampleMetadata:
    """Metadata for a VirusShare sample."""
    sha256: str
    sha1: str = ""
    md5: str = ""
    file_size: int = 0
    archive_number: str = ""
    download_time: str = ""


class VirusShareAcquirer:
    """
    Downloads malware samples from VirusShare.

    Features:
    - Hash list download from archives
    - Individual sample downloads
    - Resume support
    - Rate limiting compliance
    """

    def __init__(
        self,
        output_dir: str,
        api_key: str,
        timeout: int = 180,
    ):
        """
        Initialize the acquirer.

        Args:
            output_dir: Directory to save samples
            api_key: VirusShare API key
            timeout: Request timeout in seconds
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(exist_ok=True)

        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "TamanduaML-Trainer/1.0"
        })

        # Track downloaded samples
        self.downloaded: Set[str] = set()
        self.failed: Set[str] = set()
        self._load_existing_samples()

        # Statistics
        self.stats = {
            "hashes_fetched": 0,
            "downloaded": 0,
            "skipped": 0,
            "failed": 0,
            "total_bytes": 0,
        }

        self.last_request_time = 0.0

    def _load_existing_samples(self) -> None:
        """Load list of already downloaded samples."""
        for file in self.output_dir.glob("*.bin"):
            sha256 = file.stem
            if len(sha256) == 64:
                self.downloaded.add(sha256.lower())

        logger.info(f"Found {len(self.downloaded)} existing samples")

    def _rate_limit(self) -> None:
        """Enforce rate limiting."""
        elapsed = time.time() - self.last_request_time
        if elapsed < REQUEST_DELAY:
            time.sleep(REQUEST_DELAY - elapsed)
        self.last_request_time = time.time()

    def get_hash_list(self, archive_number: str) -> List[str]:
        """
        Get list of MD5 hashes from a VirusShare archive.

        VirusShare organizes samples into numbered archives (00000, 00001, etc.)
        Each archive contains ~65K samples.

        Args:
            archive_number: Archive number (e.g., "00400")

        Returns:
            List of MD5 hashes
        """
        self._rate_limit()

        # VirusShare hash lists are publicly available
        hash_list_url = f"https://virusshare.com/hashfiles/VirusShare_{archive_number}.md5"

        try:
            logger.info(f"Fetching hash list for archive {archive_number}...")
            response = self.session.get(hash_list_url, timeout=self.timeout)

            if response.status_code != 200:
                logger.error(f"Failed to fetch hash list: HTTP {response.status_code}")
                return []

            # Parse hash list (one MD5 per line, skip comments)
            hashes = []
            for line in response.text.splitlines():
                line = line.strip()
                if line and not line.startswith('#'):
                    hashes.append(line.lower())

            self.stats["hashes_fetched"] += len(hashes)
            logger.info(f"Found {len(hashes)} hashes in archive {archive_number}")

            return hashes

        except Exception as e:
            logger.error(f"Error fetching hash list: {e}")
            return []

    def download_sample_by_md5(self, md5: str) -> Optional[VirusSampleMetadata]:
        """
        Download a sample by MD5 hash using the API.

        Args:
            md5: MD5 hash of the sample

        Returns:
            VirusSampleMetadata if successful, None otherwise
        """
        self._rate_limit()

        try:
            # VirusShare API endpoint for downloads
            url = f"{VIRUSSHARE_DOWNLOAD_BASE}?apikey={self.api_key}&hash={md5}"

            response = self.session.get(url, timeout=self.timeout)

            if response.status_code == 404:
                logger.debug(f"Sample not found: {md5}")
                self.stats["failed"] += 1
                return None

            if response.status_code == 429:
                logger.warning("Rate limited, waiting 60 seconds...")
                time.sleep(60)
                return self.download_sample_by_md5(md5)

            if response.status_code != 200:
                logger.warning(f"Download failed for {md5}: HTTP {response.status_code}")
                self.stats["failed"] += 1
                return None

            sample_data = response.content

            # Compute hashes
            computed_md5 = hashlib.md5(sample_data).hexdigest().lower()
            computed_sha256 = hashlib.sha256(sample_data).hexdigest().lower()
            computed_sha1 = hashlib.sha1(sample_data).hexdigest().lower()

            if computed_md5 != md5.lower():
                logger.warning(f"MD5 mismatch for {md5}")
                self.stats["failed"] += 1
                return None

            # Check if already downloaded (by SHA256)
            if computed_sha256 in self.downloaded:
                self.stats["skipped"] += 1
                return None

            # Save sample
            output_path = self.output_dir / f"{computed_sha256}.bin"
            with open(output_path, 'wb') as f:
                f.write(sample_data)

            self.downloaded.add(computed_sha256)
            self.stats["downloaded"] += 1
            self.stats["total_bytes"] += len(sample_data)

            from datetime import datetime
            metadata = VirusSampleMetadata(
                sha256=computed_sha256,
                sha1=computed_sha1,
                md5=computed_md5,
                file_size=len(sample_data),
                download_time=datetime.now().isoformat()
            )

            return metadata

        except Exception as e:
            logger.warning(f"Download failed for {md5}: {e}")
            self.stats["failed"] += 1
            return None

    def acquire_from_archive(
        self,
        archive_number: str,
        count: int,
        save_metadata: bool = True
    ) -> List[VirusSampleMetadata]:
        """
        Acquire samples from a specific archive.

        Args:
            archive_number: Archive number (e.g., "00400")
            count: Maximum number of samples to download
            save_metadata: Whether to save metadata JSON files

        Returns:
            List of successfully downloaded sample metadata
        """
        hashes = self.get_hash_list(archive_number)

        if not hashes:
            logger.warning(f"No hashes found for archive {archive_number}")
            return []

        downloaded_metadata = []
        downloaded_count = 0

        logger.info(f"Downloading up to {count} samples from archive {archive_number}...")

        for i, md5 in enumerate(hashes):
            if downloaded_count >= count:
                break

            metadata = self.download_sample_by_md5(md5)

            if metadata:
                metadata.archive_number = archive_number
                downloaded_metadata.append(metadata)
                downloaded_count += 1

                if save_metadata:
                    self._save_metadata(metadata)

            # Progress report
            if (i + 1) % 100 == 0:
                logger.info(f"Progress: {i + 1}/{len(hashes)} hashes checked, "
                           f"{downloaded_count} downloaded")

        return downloaded_metadata

    def acquire_from_archive_range(
        self,
        start_archive: str,
        end_archive: str,
        count_per_archive: int,
        save_metadata: bool = True
    ) -> List[VirusSampleMetadata]:
        """
        Acquire samples from a range of archives.

        Args:
            start_archive: Starting archive number
            end_archive: Ending archive number (inclusive)
            count_per_archive: Samples to download from each archive
            save_metadata: Whether to save metadata JSON files

        Returns:
            List of successfully downloaded sample metadata
        """
        all_metadata = []

        start = int(start_archive)
        end = int(end_archive)

        for archive_num in range(start, end + 1):
            archive_str = f"{archive_num:05d}"
            metadata = self.acquire_from_archive(
                archive_str, count_per_archive, save_metadata
            )
            all_metadata.extend(metadata)

            logger.info(f"Archive {archive_str} complete: {len(metadata)} samples")

        return all_metadata

    def _save_metadata(self, metadata: VirusSampleMetadata) -> None:
        """Save sample metadata to JSON file."""
        metadata_path = self.metadata_dir / f"{metadata.sha256}.json"

        with open(metadata_path, 'w') as f:
            json.dump({
                "sha256": metadata.sha256,
                "sha1": metadata.sha1,
                "md5": metadata.md5,
                "file_size": metadata.file_size,
                "archive_number": metadata.archive_number,
                "download_time": metadata.download_time,
                "source": "virusshare",
            }, f, indent=2)

    def print_stats(self) -> None:
        """Print download statistics."""
        print("\n" + "=" * 50)
        print("VirusShare Acquisition Statistics")
        print("=" * 50)
        print(f"Hashes fetched:     {self.stats['hashes_fetched']}")
        print(f"Samples downloaded: {self.stats['downloaded']}")
        print(f"Samples skipped:    {self.stats['skipped']}")
        print(f"Samples failed:     {self.stats['failed']}")
        print(f"Total bytes:        {self.stats['total_bytes']:,}")
        print(f"Total in directory: {len(self.downloaded)}")
        print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Download malware samples from VirusShare",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download from a specific archive
    python acquire_virusshare.py --output data/malware --api-key KEY --archive 00400 --count 1000

    # Download from multiple archives
    python acquire_virusshare.py --output data/malware --api-key KEY --archive-range 00400 00410 --count-per-archive 500

    # Use API key from environment variable
    export VIRUSSHARE_API_KEY=your_key
    python acquire_virusshare.py --output data/malware --archive 00400 --count 1000

Note: VirusShare requires registration at https://virusshare.com to obtain an API key.

WARNING: This downloads real malware. Use only in isolated environments!
        """
    )

    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for samples")
    parser.add_argument("--api-key", type=str,
                        default=os.environ.get("VIRUSSHARE_API_KEY"),
                        help="VirusShare API key (or set VIRUSSHARE_API_KEY env var)")
    parser.add_argument("--archive", type=str,
                        help="Archive number to download from (e.g., 00400)")
    parser.add_argument("--archive-range", nargs=2, type=str,
                        metavar=("START", "END"),
                        help="Range of archives to download from")
    parser.add_argument("--count", "-n", type=int, default=100,
                        help="Number of samples to download (per archive if using range)")
    parser.add_argument("--count-per-archive", type=int,
                        help="Override count per archive when using --archive-range")
    parser.add_argument("--timeout", type=int, default=180,
                        help="Request timeout in seconds")

    args = parser.parse_args()

    if not args.api_key:
        logger.error("API key required. Use --api-key or set VIRUSSHARE_API_KEY")
        sys.exit(1)

    if not args.archive and not args.archive_range:
        logger.error("Specify --archive or --archive-range")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("WARNING: This script downloads REAL MALWARE samples!")
    print("Only run in isolated/sandbox environments!")
    print("=" * 60 + "\n")

    acquirer = VirusShareAcquirer(
        output_dir=args.output,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    if args.archive_range:
        count = args.count_per_archive or args.count
        metadata = acquirer.acquire_from_archive_range(
            args.archive_range[0],
            args.archive_range[1],
            count
        )
    else:
        metadata = acquirer.acquire_from_archive(
            args.archive,
            args.count
        )

    acquirer.print_stats()

    # Save manifest
    if metadata:
        manifest_path = Path(args.output) / "virusshare_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump([{
                "sha256": m.sha256,
                "md5": m.md5,
                "archive": m.archive_number,
            } for m in metadata], f, indent=2)

        logger.info(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
