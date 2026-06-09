#!/usr/bin/env python3
"""
VirusTotal Data Acquisition Script.

Downloads malware samples and enrichment data from VirusTotal API.
Requires a VirusTotal API key (Premium API recommended for bulk downloads).

Features:
- Sample downloads by hash
- Behavioral reports
- Detection metadata enrichment
- Family/label extraction

WARNING: This script downloads real malware samples.
Only run in isolated/sandbox environments.

Usage:
    # Download samples from a hash list
    python acquire_virustotal.py --output data/malware --api-key KEY --hash-file hashes.txt

    # Download with enrichment data
    python acquire_virustotal.py --output data/malware --api-key KEY --hash-file hashes.txt --enrich

    # Search and download (Premium API only)
    python acquire_virustotal.py --output data/malware --api-key KEY --search "type:peexe positives:50+" --count 500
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

# VirusTotal API configuration
VT_API_BASE = "https://www.virustotal.com/api/v3"

# Rate limits (adjust based on API tier)
# Public API: 4 requests/minute
# Premium API: Higher limits
PUBLIC_REQUESTS_PER_MINUTE = 4
PREMIUM_REQUESTS_PER_MINUTE = 1000
REQUEST_DELAY_PUBLIC = 60.0 / PUBLIC_REQUESTS_PER_MINUTE


@dataclass
class VTSampleMetadata:
    """Metadata for a VirusTotal sample."""
    sha256: str
    sha1: str = ""
    md5: str = ""
    file_size: int = 0
    file_type: str = ""
    detection_rate: float = 0.0
    malicious_count: int = 0
    total_engines: int = 0
    suggested_family: str = ""
    tags: List[str] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    first_submission: str = ""
    last_analysis: str = ""
    behavioral_report: Dict = field(default_factory=dict)
    download_time: str = ""


class VirusTotalAcquirer:
    """
    Downloads malware samples from VirusTotal.

    Features:
    - Hash-based downloads
    - Metadata enrichment
    - Behavioral reports (Premium)
    - Intelligence search (Premium)
    - Rate limiting
    """

    def __init__(
        self,
        output_dir: str,
        api_key: str,
        premium: bool = False,
        timeout: int = 120,
    ):
        """
        Initialize the acquirer.

        Args:
            output_dir: Directory to save samples
            api_key: VirusTotal API key
            premium: Whether using Premium API
            timeout: Request timeout in seconds
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(exist_ok=True)

        self.api_key = api_key
        self.premium = premium
        self.timeout = timeout

        self.session = requests.Session()
        self.session.headers.update({
            "x-apikey": api_key,
            "Accept": "application/json",
        })

        self.request_delay = 0.1 if premium else REQUEST_DELAY_PUBLIC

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
            "enriched": 0,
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
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)
        self.last_request_time = time.time()

    def _api_request(
        self,
        endpoint: str,
        method: str = "GET",
        params: Optional[Dict] = None,
        stream: bool = False
    ) -> Optional[requests.Response]:
        """Make a rate-limited API request."""
        self._rate_limit()

        url = f"{VT_API_BASE}/{endpoint}"

        try:
            if method == "GET":
                response = self.session.get(
                    url, params=params, timeout=self.timeout, stream=stream
                )
            else:
                response = self.session.post(
                    url, json=params, timeout=self.timeout
                )

            if response.status_code == 429:
                logger.warning("Rate limited, waiting 60 seconds...")
                time.sleep(60)
                return self._api_request(endpoint, method, params, stream)

            return response

        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return None

    def get_file_info(self, file_hash: str) -> Optional[Dict]:
        """
        Get file information from VirusTotal.

        Args:
            file_hash: SHA256, SHA1, or MD5 hash

        Returns:
            File info dict or None
        """
        response = self._api_request(f"files/{file_hash}")

        if not response or response.status_code != 200:
            return None

        data = response.json()
        return data.get("data", {}).get("attributes", {})

    def download_sample(self, file_hash: str) -> Optional[bytes]:
        """
        Download a sample from VirusTotal.

        Note: Requires Premium API for actual file downloads.

        Args:
            file_hash: SHA256, SHA1, or MD5 hash

        Returns:
            Sample bytes or None
        """
        if not self.premium:
            logger.warning("File downloads require Premium API")
            return None

        # Get download URL
        response = self._api_request(f"files/{file_hash}/download_url")

        if not response or response.status_code != 200:
            return None

        data = response.json()
        download_url = data.get("data")

        if not download_url:
            return None

        # Download file
        self._rate_limit()
        try:
            dl_response = self.session.get(download_url, timeout=self.timeout)

            if dl_response.status_code == 200:
                return dl_response.content

        except Exception as e:
            logger.error(f"Download failed: {e}")

        return None

    def get_behavioral_report(self, file_hash: str) -> Optional[Dict]:
        """
        Get behavioral analysis report.

        Args:
            file_hash: SHA256 hash

        Returns:
            Behavioral report dict or None
        """
        response = self._api_request(f"files/{file_hash}/behaviours")

        if not response or response.status_code != 200:
            return None

        data = response.json()
        return data.get("data", [])

    def search_files(
        self,
        query: str,
        limit: int = 100
    ) -> List[str]:
        """
        Search for files (Premium API only).

        Args:
            query: VT Intelligence search query
            limit: Maximum number of results

        Returns:
            List of SHA256 hashes
        """
        if not self.premium:
            logger.error("File search requires Premium API")
            return []

        hashes = []
        cursor = None

        while len(hashes) < limit:
            params = {"query": query, "limit": min(100, limit - len(hashes))}
            if cursor:
                params["cursor"] = cursor

            response = self._api_request("intelligence/search", params=params)

            if not response or response.status_code != 200:
                break

            data = response.json()
            items = data.get("data", [])

            if not items:
                break

            for item in items:
                sha256 = item.get("id") or item.get("attributes", {}).get("sha256")
                if sha256:
                    hashes.append(sha256)

            cursor = data.get("meta", {}).get("cursor")
            if not cursor:
                break

            self.stats["queried"] += len(items)

        logger.info(f"Search found {len(hashes)} files")
        return hashes[:limit]

    def acquire_by_hash(
        self,
        file_hash: str,
        enrich: bool = True,
        download: bool = True
    ) -> Optional[VTSampleMetadata]:
        """
        Acquire a sample by hash.

        Args:
            file_hash: SHA256, SHA1, or MD5 hash
            enrich: Whether to fetch enrichment data
            download: Whether to download the actual file

        Returns:
            VTSampleMetadata if successful, None otherwise
        """
        # Normalize hash
        file_hash = file_hash.strip().lower()

        # Get file info
        info = self.get_file_info(file_hash)

        if not info:
            logger.warning(f"File not found: {file_hash[:16]}...")
            self.stats["failed"] += 1
            return None

        sha256 = info.get("sha256", "").lower()

        if sha256 in self.downloaded:
            self.stats["skipped"] += 1
            return None

        # Extract metadata
        last_analysis = info.get("last_analysis_stats", {})
        malicious = last_analysis.get("malicious", 0)
        total = sum(last_analysis.values())

        metadata = VTSampleMetadata(
            sha256=sha256,
            sha1=info.get("sha1", ""),
            md5=info.get("md5", ""),
            file_size=info.get("size", 0),
            file_type=info.get("type_tag", ""),
            detection_rate=malicious / total if total > 0 else 0.0,
            malicious_count=malicious,
            total_engines=total,
            suggested_family=self._extract_family(info),
            tags=info.get("tags", []),
            names=info.get("names", [])[:10],
            first_submission=info.get("first_submission_date", ""),
            last_analysis=info.get("last_analysis_date", ""),
            download_time=datetime.now().isoformat(),
        )

        # Get behavioral report if enriching
        if enrich:
            behaviors = self.get_behavioral_report(sha256)
            if behaviors:
                metadata.behavioral_report = self._summarize_behaviors(behaviors)
                self.stats["enriched"] += 1

        # Download actual file
        if download and self.premium:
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
                self.stats["failed"] += 1
                # Still return metadata even if download failed
        else:
            # Just mark as processed for metadata-only mode
            self.downloaded.add(sha256)
            self.stats["downloaded"] += 1

        return metadata

    def _extract_family(self, info: Dict) -> str:
        """Extract malware family from VT results."""
        # Try popular_threat_classification
        classification = info.get("popular_threat_classification", {})
        family = classification.get("suggested_threat_label", "")
        if family:
            return family

        # Try signature names from results
        results = info.get("last_analysis_results", {})
        families = {}

        for engine, result in results.items():
            if result.get("category") == "malicious":
                family = result.get("result", "")
                if family:
                    # Extract family from result string
                    parts = family.replace("/", ".").split(".")
                    for part in parts:
                        if len(part) > 3 and not part.isdigit():
                            families[part.lower()] = families.get(part.lower(), 0) + 1

        if families:
            return max(families, key=families.get)

        return "unknown"

    def _summarize_behaviors(self, behaviors: List[Dict]) -> Dict:
        """Summarize behavioral report."""
        summary = {
            "processes_created": [],
            "files_written": [],
            "registry_keys": [],
            "network_connections": [],
            "mutexes": [],
        }

        for behavior in behaviors[:5]:  # Limit to first 5 sandbox reports
            attrs = behavior.get("attributes", {})

            # Processes
            for proc in attrs.get("processes_tree", [])[:10]:
                name = proc.get("name", "")
                if name and name not in summary["processes_created"]:
                    summary["processes_created"].append(name)

            # Files
            for file_op in attrs.get("files_written", [])[:10]:
                if file_op not in summary["files_written"]:
                    summary["files_written"].append(file_op)

            # Registry
            for reg in attrs.get("registry_keys_set", [])[:10]:
                if reg not in summary["registry_keys"]:
                    summary["registry_keys"].append(reg)

            # Network
            for ip in attrs.get("ip_traffic", [])[:10]:
                dst = ip.get("destination_ip", "")
                if dst and dst not in summary["network_connections"]:
                    summary["network_connections"].append(dst)

            # Mutexes
            for mutex in attrs.get("mutexes_created", [])[:10]:
                if mutex not in summary["mutexes"]:
                    summary["mutexes"].append(mutex)

        return summary

    def acquire_from_hash_file(
        self,
        hash_file: str,
        enrich: bool = True,
        download: bool = True,
        limit: Optional[int] = None
    ) -> List[VTSampleMetadata]:
        """
        Acquire samples from a file containing hashes.

        Args:
            hash_file: Path to file with one hash per line
            enrich: Whether to fetch enrichment data
            download: Whether to download actual files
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
            metadata = self.acquire_by_hash(file_hash, enrich, download)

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
        enrich: bool = True,
        download: bool = True
    ) -> List[VTSampleMetadata]:
        """
        Search and acquire samples (Premium API only).

        Args:
            query: VT Intelligence search query
            count: Number of samples to acquire
            enrich: Whether to fetch enrichment data
            download: Whether to download files

        Returns:
            List of sample metadata
        """
        hashes = self.search_files(query, count)

        if not hashes:
            return []

        logger.info(f"Acquiring {len(hashes)} samples from search...")

        metadata_list = []

        for i, file_hash in enumerate(hashes):
            metadata = self.acquire_by_hash(file_hash, enrich, download)

            if metadata:
                metadata_list.append(metadata)
                self._save_metadata(metadata)

            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(hashes)}")

        return metadata_list

    def _save_metadata(self, metadata: VTSampleMetadata) -> None:
        """Save sample metadata to JSON file."""
        metadata_path = self.metadata_dir / f"{metadata.sha256}.json"

        with open(metadata_path, 'w') as f:
            json.dump({
                "sha256": metadata.sha256,
                "sha1": metadata.sha1,
                "md5": metadata.md5,
                "file_size": metadata.file_size,
                "file_type": metadata.file_type,
                "detection_rate": metadata.detection_rate,
                "malicious_count": metadata.malicious_count,
                "total_engines": metadata.total_engines,
                "suggested_family": metadata.suggested_family,
                "tags": metadata.tags,
                "names": metadata.names,
                "first_submission": metadata.first_submission,
                "last_analysis": metadata.last_analysis,
                "behavioral_report": metadata.behavioral_report,
                "download_time": metadata.download_time,
                "source": "virustotal",
            }, f, indent=2)

    def print_stats(self) -> None:
        """Print acquisition statistics."""
        print("\n" + "=" * 50)
        print("VirusTotal Acquisition Statistics")
        print("=" * 50)
        print(f"Samples queried:    {self.stats['queried']}")
        print(f"Samples downloaded: {self.stats['downloaded']}")
        print(f"Samples enriched:   {self.stats['enriched']}")
        print(f"Samples skipped:    {self.stats['skipped']}")
        print(f"Samples failed:     {self.stats['failed']}")
        print(f"Total bytes:        {self.stats['total_bytes']:,}")
        print(f"Total in directory: {len(self.downloaded)}")
        print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Download malware samples from VirusTotal",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download from hash list (metadata only for free API)
    python acquire_virustotal.py --output data/malware --api-key KEY --hash-file hashes.txt

    # Download with enrichment
    python acquire_virustotal.py --output data/malware --api-key KEY --hash-file hashes.txt --enrich

    # Search and download (Premium API required)
    python acquire_virustotal.py --output data/malware --api-key KEY --premium \\
        --search "type:peexe positives:50+ size:100kb-" --count 500

VT Intelligence Search Examples (Premium):
    type:peexe positives:50+            # PE files with 50+ detections
    tag:ransomware                       # Tagged as ransomware
    signature:emotet                     # Emotet family
    behaviour:"cmd.exe /c"               # Behavioral indicator

WARNING: This downloads real malware. Use only in isolated environments!
        """
    )

    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for samples")
    parser.add_argument("--api-key", type=str,
                        default=os.environ.get("VT_API_KEY"),
                        help="VirusTotal API key (or set VT_API_KEY env var)")
    parser.add_argument("--premium", action="store_true",
                        help="Use Premium API (enables downloads and search)")
    parser.add_argument("--hash-file", type=str,
                        help="File containing hashes (one per line)")
    parser.add_argument("--search", type=str,
                        help="VT Intelligence search query (Premium only)")
    parser.add_argument("--count", "-n", type=int, default=100,
                        help="Number of samples to process")
    parser.add_argument("--enrich", action="store_true",
                        help="Fetch enrichment data (behavioral reports)")
    parser.add_argument("--no-download", action="store_true",
                        help="Only fetch metadata, don't download files")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Request timeout in seconds")

    args = parser.parse_args()

    if not args.api_key:
        logger.error("API key required. Use --api-key or set VT_API_KEY")
        sys.exit(1)

    if not args.hash_file and not args.search:
        logger.error("Specify --hash-file or --search")
        sys.exit(1)

    if args.search and not args.premium:
        logger.error("Search requires Premium API (--premium)")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("WARNING: This script downloads REAL MALWARE samples!")
    print("Only run in isolated/sandbox environments!")
    print("=" * 60 + "\n")

    acquirer = VirusTotalAcquirer(
        output_dir=args.output,
        api_key=args.api_key,
        premium=args.premium,
        timeout=args.timeout,
    )

    download = not args.no_download

    if args.search:
        metadata = acquirer.acquire_from_search(
            args.search, args.count, args.enrich, download
        )
    else:
        metadata = acquirer.acquire_from_hash_file(
            args.hash_file, args.enrich, download, args.count
        )

    acquirer.print_stats()

    # Save manifest
    if metadata:
        manifest_path = Path(args.output) / "virustotal_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump([{
                "sha256": m.sha256,
                "family": m.suggested_family,
                "detection_rate": m.detection_rate,
                "file_type": m.file_type,
            } for m in metadata], f, indent=2)

        logger.info(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
