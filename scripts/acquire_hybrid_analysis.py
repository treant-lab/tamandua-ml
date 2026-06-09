#!/usr/bin/env python3
"""
Hybrid Analysis Data Acquisition Script.

Downloads malware samples and sandbox reports from Hybrid Analysis (hybrid-analysis.com).
Requires a Hybrid Analysis API key.

Features:
- Sample downloads by hash
- Sandbox analysis reports
- MITRE ATT&CK mapping
- IOC extraction

WARNING: This script downloads real malware samples.
Only run in isolated/sandbox environments.

Usage:
    # Download samples from a hash list
    python acquire_hybrid_analysis.py --output data/malware --api-key KEY --hash-file hashes.txt

    # Search and download
    python acquire_hybrid_analysis.py --output data/malware --api-key KEY --search "filetype:pe" --count 500

    # Download with sandbox reports
    python acquire_hybrid_analysis.py --output data/malware --api-key KEY --hash-file hashes.txt --sandbox-reports
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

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

# Hybrid Analysis API configuration
HA_API_BASE = "https://www.hybrid-analysis.com/api/v2"

# Rate limiting
REQUESTS_PER_MINUTE = 200  # Adjust based on API tier
REQUEST_DELAY = 60.0 / REQUESTS_PER_MINUTE


@dataclass
class HASampleMetadata:
    """Metadata for a Hybrid Analysis sample."""
    sha256: str
    sha1: str = ""
    md5: str = ""
    file_size: int = 0
    file_type: str = ""
    verdict: str = ""
    threat_score: int = 0
    threat_level: int = 0
    av_detect: float = 0.0
    vx_family: str = ""
    tags: List[str] = field(default_factory=list)
    mitre_attcks: List[Dict] = field(default_factory=list)
    indicators: Dict = field(default_factory=dict)
    sandbox_environment: str = ""
    analysis_time: str = ""
    download_time: str = ""


class HybridAnalysisAcquirer:
    """
    Downloads malware samples from Hybrid Analysis.

    Features:
    - Hash-based downloads
    - Search functionality
    - Sandbox reports
    - MITRE ATT&CK mapping
    - IOC extraction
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
            api_key: Hybrid Analysis API key
            timeout: Request timeout in seconds
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(exist_ok=True)

        self.reports_dir = self.output_dir / "sandbox_reports"
        self.reports_dir.mkdir(exist_ok=True)

        self.api_key = api_key
        self.timeout = timeout

        self.session = requests.Session()
        self.session.headers.update({
            "api-key": api_key,
            "User-Agent": "Falcon Sandbox",
            "Accept": "application/json",
        })

        # Track downloaded samples
        self.downloaded: Set[str] = set()
        self.failed: Set[str] = set()
        self._load_existing_samples()

        # Statistics
        self.stats = {
            "queried": 0,
            "downloaded": 0,
            "skipped": 0,
            "failed": 0,
            "reports_fetched": 0,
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

    def _api_request(
        self,
        endpoint: str,
        method: str = "GET",
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
    ) -> Optional[requests.Response]:
        """Make a rate-limited API request."""
        self._rate_limit()

        url = f"{HA_API_BASE}/{endpoint}"

        try:
            if method == "GET":
                response = self.session.get(url, params=params, timeout=self.timeout)
            else:
                response = self.session.post(url, data=data, timeout=self.timeout)

            if response.status_code == 429:
                logger.warning("Rate limited, waiting 60 seconds...")
                time.sleep(60)
                return self._api_request(endpoint, method, params, data)

            return response

        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return None

    def search_samples(
        self,
        query: str,
        limit: int = 100
    ) -> List[Dict]:
        """
        Search for samples.

        Args:
            query: Search query (e.g., "filetype:pe verdict:malicious")
            limit: Maximum results

        Returns:
            List of sample info dictionaries
        """
        logger.info(f"Searching for samples: {query}")

        samples = []
        offset = 0

        while len(samples) < limit:
            response = self._api_request(
                "search/terms",
                method="POST",
                data={"query": query, "limit": 100, "offset": offset}
            )

            if not response or response.status_code != 200:
                logger.error(f"Search failed: {response.status_code if response else 'No response'}")
                break

            data = response.json()
            results = data.get("result", [])

            if not results:
                break

            samples.extend(results)
            offset += len(results)
            self.stats["queried"] += len(results)

            if len(results) < 100:
                break

        logger.info(f"Search found {len(samples)} samples")
        return samples[:limit]

    def get_sample_summary(self, sha256: str) -> Optional[Dict]:
        """
        Get sample summary/overview.

        Args:
            sha256: SHA256 hash

        Returns:
            Sample summary dict or None
        """
        response = self._api_request(f"overview/{sha256}")

        if not response or response.status_code != 200:
            return None

        return response.json()

    def get_sandbox_report(self, sha256: str, environment_id: int = 100) -> Optional[Dict]:
        """
        Get sandbox analysis report.

        Environment IDs:
        - 100: Windows 7 32-bit
        - 110: Windows 7 64-bit
        - 120: Windows 10 64-bit
        - 200: Android
        - 300: Linux

        Args:
            sha256: SHA256 hash
            environment_id: Sandbox environment ID

        Returns:
            Sandbox report dict or None
        """
        response = self._api_request(
            f"report/{sha256}:{environment_id}/summary"
        )

        if not response or response.status_code != 200:
            return None

        return response.json()

    def download_sample(self, sha256: str) -> Optional[bytes]:
        """
        Download a sample.

        Args:
            sha256: SHA256 hash

        Returns:
            Sample bytes or None
        """
        response = self._api_request(
            f"overview/{sha256}/sample",
            method="GET"
        )

        if not response or response.status_code != 200:
            return None

        return response.content

    def acquire_by_hash(
        self,
        sha256: str,
        fetch_report: bool = True,
        download: bool = True
    ) -> Optional[HASampleMetadata]:
        """
        Acquire a sample by hash.

        Args:
            sha256: SHA256 hash
            fetch_report: Whether to fetch sandbox report
            download: Whether to download the file

        Returns:
            HASampleMetadata if successful, None otherwise
        """
        sha256 = sha256.strip().lower()

        if sha256 in self.downloaded:
            self.stats["skipped"] += 1
            return None

        # Get summary
        summary = self.get_sample_summary(sha256)

        if not summary:
            logger.warning(f"Sample not found: {sha256[:16]}...")
            self.stats["failed"] += 1
            return None

        # Extract metadata
        metadata = HASampleMetadata(
            sha256=sha256,
            sha1=summary.get("sha1", ""),
            md5=summary.get("md5", ""),
            file_size=summary.get("size", 0),
            file_type=summary.get("type", ""),
            verdict=summary.get("verdict", ""),
            threat_score=summary.get("threat_score", 0),
            threat_level=summary.get("threat_level", 0),
            av_detect=summary.get("av_detect", 0.0),
            vx_family=summary.get("vx_family", ""),
            tags=summary.get("tags", []),
            download_time=datetime.now().isoformat(),
        )

        # Get sandbox report
        if fetch_report:
            # Try different environments
            for env_id in [120, 110, 100]:  # Win10, Win7-64, Win7-32
                report = self.get_sandbox_report(sha256, env_id)
                if report:
                    metadata.sandbox_environment = str(env_id)
                    metadata.analysis_time = report.get("analysis_start_time", "")

                    # Extract MITRE ATT&CK
                    mitre = report.get("mitre_attcks", [])
                    metadata.mitre_attcks = [
                        {"tactic": m.get("tactic"), "technique": m.get("technique"), "id": m.get("attck_id")}
                        for m in mitre
                    ]

                    # Extract indicators
                    metadata.indicators = {
                        "domains": report.get("domains", [])[:20],
                        "hosts": report.get("hosts", [])[:20],
                        "compromised_hosts": report.get("compromised_hosts", [])[:10],
                        "extracted_files": [f.get("sha256") for f in report.get("extracted_files", [])[:10]],
                        "processes": [p.get("name") for p in report.get("processes", [])[:20]],
                        "registry_keys": report.get("registry", [])[:20],
                    }

                    self.stats["reports_fetched"] += 1

                    # Save report
                    report_path = self.reports_dir / f"{sha256}.json"
                    with open(report_path, 'w') as f:
                        json.dump(report, f, indent=2)

                    break

        # Download file
        if download:
            sample_data = self.download_sample(sha256)

            if sample_data:
                # Verify hash
                computed_sha256 = hashlib.sha256(sample_data).hexdigest().lower()
                if computed_sha256 != sha256:
                    logger.warning(f"Hash mismatch for {sha256[:16]}...")
                    self.stats["failed"] += 1
                    return None

                # Save sample
                output_path = self.output_dir / f"{sha256}.bin"
                with open(output_path, 'wb') as f:
                    f.write(sample_data)

                self.downloaded.add(sha256)
                self.stats["downloaded"] += 1
                self.stats["total_bytes"] += len(sample_data)
                metadata.file_size = len(sample_data)
            else:
                logger.warning(f"Failed to download {sha256[:16]}...")
                self.stats["failed"] += 1
                # Return metadata even if download failed
        else:
            self.downloaded.add(sha256)
            self.stats["downloaded"] += 1

        return metadata

    def acquire_from_hash_file(
        self,
        hash_file: str,
        fetch_report: bool = True,
        download: bool = True,
        limit: Optional[int] = None
    ) -> List[HASampleMetadata]:
        """
        Acquire samples from a file containing hashes.

        Args:
            hash_file: Path to file with one hash per line
            fetch_report: Whether to fetch sandbox reports
            download: Whether to download files
            limit: Maximum samples to process

        Returns:
            List of sample metadata
        """
        with open(hash_file, 'r') as f:
            hashes = [line.strip() for line in f if line.strip() and not line.startswith('#')]

        if limit:
            hashes = hashes[:limit]

        logger.info(f"Processing {len(hashes)} hashes from {hash_file}...")

        metadata_list = []

        for i, file_hash in enumerate(hashes):
            metadata = self.acquire_by_hash(file_hash, fetch_report, download)

            if metadata:
                metadata_list.append(metadata)
                self._save_metadata(metadata)

            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(hashes)} "
                           f"(downloaded: {self.stats['downloaded']}, "
                           f"failed: {self.stats['failed']})")

        return metadata_list

    def acquire_from_search(
        self,
        query: str,
        count: int,
        fetch_report: bool = True,
        download: bool = True
    ) -> List[HASampleMetadata]:
        """
        Search and acquire samples.

        Args:
            query: Search query
            count: Number of samples to acquire
            fetch_report: Whether to fetch sandbox reports
            download: Whether to download files

        Returns:
            List of sample metadata
        """
        results = self.search_samples(query, count)

        if not results:
            return []

        logger.info(f"Acquiring {len(results)} samples from search...")

        metadata_list = []

        for i, result in enumerate(results):
            sha256 = result.get("sha256", "")
            if not sha256:
                continue

            metadata = self.acquire_by_hash(sha256, fetch_report, download)

            if metadata:
                metadata_list.append(metadata)
                self._save_metadata(metadata)

            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(results)}")

        return metadata_list

    def _save_metadata(self, metadata: HASampleMetadata) -> None:
        """Save sample metadata to JSON file."""
        metadata_path = self.metadata_dir / f"{metadata.sha256}.json"

        with open(metadata_path, 'w') as f:
            json.dump({
                "sha256": metadata.sha256,
                "sha1": metadata.sha1,
                "md5": metadata.md5,
                "file_size": metadata.file_size,
                "file_type": metadata.file_type,
                "verdict": metadata.verdict,
                "threat_score": metadata.threat_score,
                "threat_level": metadata.threat_level,
                "av_detect": metadata.av_detect,
                "vx_family": metadata.vx_family,
                "tags": metadata.tags,
                "mitre_attcks": metadata.mitre_attcks,
                "indicators": metadata.indicators,
                "sandbox_environment": metadata.sandbox_environment,
                "analysis_time": metadata.analysis_time,
                "download_time": metadata.download_time,
                "source": "hybrid_analysis",
            }, f, indent=2)

    def print_stats(self) -> None:
        """Print acquisition statistics."""
        print("\n" + "=" * 50)
        print("Hybrid Analysis Acquisition Statistics")
        print("=" * 50)
        print(f"Samples queried:    {self.stats['queried']}")
        print(f"Samples downloaded: {self.stats['downloaded']}")
        print(f"Reports fetched:    {self.stats['reports_fetched']}")
        print(f"Samples skipped:    {self.stats['skipped']}")
        print(f"Samples failed:     {self.stats['failed']}")
        print(f"Total bytes:        {self.stats['total_bytes']:,}")
        print(f"Total in directory: {len(self.downloaded)}")
        print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Download malware samples from Hybrid Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download from hash list
    python acquire_hybrid_analysis.py --output data/malware --api-key KEY --hash-file hashes.txt

    # Search and download PE malware
    python acquire_hybrid_analysis.py --output data/malware --api-key KEY \\
        --search "filetype:pe verdict:malicious" --count 500

    # Download with sandbox reports
    python acquire_hybrid_analysis.py --output data/malware --api-key KEY \\
        --hash-file hashes.txt --sandbox-reports

Search Query Examples:
    filetype:pe                     # PE files
    verdict:malicious               # Malicious verdict
    vxfamily:emotet                 # Emotet family
    filetype:pe verdict:malicious   # Malicious PE files

Get API key at: https://www.hybrid-analysis.com/my-account?tab=%23api-key-tab

WARNING: This downloads real malware. Use only in isolated environments!
        """
    )

    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for samples")
    parser.add_argument("--api-key", type=str,
                        default=os.environ.get("HA_API_KEY"),
                        help="Hybrid Analysis API key (or set HA_API_KEY env var)")
    parser.add_argument("--hash-file", type=str,
                        help="File containing hashes (one per line)")
    parser.add_argument("--search", type=str,
                        help="Search query")
    parser.add_argument("--count", "-n", type=int, default=100,
                        help="Number of samples to process")
    parser.add_argument("--sandbox-reports", action="store_true",
                        help="Fetch sandbox analysis reports")
    parser.add_argument("--no-download", action="store_true",
                        help="Only fetch metadata, don't download files")
    parser.add_argument("--timeout", type=int, default=180,
                        help="Request timeout in seconds")

    args = parser.parse_args()

    if not args.api_key:
        logger.error("API key required. Use --api-key or set HA_API_KEY")
        sys.exit(1)

    if not args.hash_file and not args.search:
        logger.error("Specify --hash-file or --search")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("WARNING: This script downloads REAL MALWARE samples!")
    print("Only run in isolated/sandbox environments!")
    print("=" * 60 + "\n")

    acquirer = HybridAnalysisAcquirer(
        output_dir=args.output,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    download = not args.no_download

    if args.search:
        metadata = acquirer.acquire_from_search(
            args.search, args.count, args.sandbox_reports, download
        )
    else:
        metadata = acquirer.acquire_from_hash_file(
            args.hash_file, args.sandbox_reports, download, args.count
        )

    acquirer.print_stats()

    # Save manifest
    if metadata:
        manifest_path = Path(args.output) / "hybrid_analysis_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump([{
                "sha256": m.sha256,
                "family": m.vx_family,
                "verdict": m.verdict,
                "threat_score": m.threat_score,
                "file_type": m.file_type,
            } for m in metadata], f, indent=2)

        logger.info(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
