"""
Goodware collector from trusted sources.

Collects legitimate executables from:
- Windows SDK (PE files)
- Python standard library (.pyc files)
- System directories (System32, /usr/bin)
- macOS Applications

Usage:
    from src.data.goodware_collector import GoodwareCollector, TrustedSource

    collector = GoodwareCollector(output_dir="data/raw/goodware")

    # Collect from Windows SDK
    collector.collect_from_source(TrustedSource.WINDOWS_SDK, max_samples=500)

    # Collect from Python stdlib
    collector.collect_from_source(TrustedSource.PYTHON_STDLIB, max_samples=500)

    # Collect from multiple sources
    collector.collect_all(max_per_source=250)
"""

import hashlib
import json
import logging
import os
import platform
import shutil
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrustedSource(Enum):
    """Trusted sources for goodware samples."""
    WINDOWS_SDK = "windows_sdk"
    PYTHON_STDLIB = "python_stdlib"
    SYSTEM32 = "system32"
    USR_BIN = "usr_bin"
    APPLICATIONS = "applications"
    PROGRAM_FILES = "program_files"


@dataclass
class GoodwareMetadata:
    """Metadata for a collected goodware sample."""
    sha256: str
    sha1: str = ""
    md5: str = ""
    original_path: str = ""
    filename: str = ""
    file_type: str = ""
    file_size: int = 0
    source: str = ""
    platform: str = ""
    collected_time: str = ""
    signed: bool = False
    signer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class CollectionStats:
    """Statistics for collection progress."""
    scanned: int = 0
    collected: int = 0
    skipped: int = 0
    invalid: int = 0
    total_bytes: int = 0

    def summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        return {
            "scanned": self.scanned,
            "collected": self.collected,
            "skipped": self.skipped,
            "invalid": self.invalid,
            "total_bytes": self.total_bytes,
        }


class GoodwareCollector:
    """
    Collector for legitimate executables from trusted sources.

    Features:
    - Platform-aware collection (Windows, Linux, macOS)
    - File type filtering (PE, ELF, Mach-O)
    - Hash-based deduplication
    - Metadata persistence
    """

    # Magic bytes for file type detection
    PE_MAGIC = b'MZ'
    ELF_MAGIC = b'\x7fELF'
    MACHO_MAGIC_32_LE = b'\xfe\xed\xfa\xce'
    MACHO_MAGIC_32_BE = b'\xce\xfa\xed\xfe'
    MACHO_MAGIC_64_LE = b'\xfe\xed\xfa\xcf'
    MACHO_MAGIC_64_BE = b'\xcf\xfa\xed\xfe'
    MACHO_FAT = b'\xca\xfe\xba\xbe'
    PYC_MAGIC = b'\x63\x00\x00\x00'  # Python compiled

    def __init__(
        self,
        output_dir: str,
        min_file_size: int = 1024,
        max_file_size: int = 50 * 1024 * 1024,  # 50MB
    ):
        """
        Initialize the collector.

        Args:
            output_dir: Directory to save collected samples
            min_file_size: Minimum file size to collect
            max_file_size: Maximum file size to collect
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(exist_ok=True)

        self.min_file_size = min_file_size
        self.max_file_size = max_file_size
        self.platform = platform.system().lower()

        # Track collected samples
        self.collected_hashes: Set[str] = set()
        self._load_existing_samples()

        # Statistics
        self.stats = CollectionStats()

    def _load_existing_samples(self) -> None:
        """Load list of already collected samples."""
        for file in self.output_dir.glob("*.bin"):
            sha256 = file.stem.lower()
            if len(sha256) == 64:
                self.collected_hashes.add(sha256)

        logger.info(f"Found {len(self.collected_hashes)} existing samples")

    def _detect_file_type(self, data: bytes) -> Optional[str]:
        """
        Detect file type from magic bytes.

        Args:
            data: First bytes of file

        Returns:
            File type string or None
        """
        if len(data) < 4:
            return None

        # Check PE
        if data[:2] == self.PE_MAGIC:
            return "pe"

        # Check ELF
        if data[:4] == self.ELF_MAGIC:
            return "elf"

        # Check Mach-O
        if data[:4] in (self.MACHO_MAGIC_32_LE, self.MACHO_MAGIC_32_BE,
                        self.MACHO_MAGIC_64_LE, self.MACHO_MAGIC_64_BE,
                        self.MACHO_FAT):
            return "macho"

        return None

    def _is_valid_executable(self, file_path: Path) -> bool:
        """
        Check if file is a valid executable for the current platform.

        Args:
            file_path: Path to file

        Returns:
            True if valid executable
        """
        try:
            if not file_path.is_file():
                return False

            file_size = file_path.stat().st_size

            if file_size < self.min_file_size or file_size > self.max_file_size:
                return False

            # Read header
            with open(file_path, 'rb') as f:
                header = f.read(64)

            file_type = self._detect_file_type(header)

            if file_type is None:
                return False

            # Platform-specific validation
            if self.platform == "windows":
                return file_type == "pe"
            elif self.platform == "linux":
                return file_type == "elf"
            elif self.platform == "darwin":
                return file_type == "macho"
            else:
                return file_type in ("pe", "elf", "macho")

        except (OSError, IOError):
            return False

    def _hash_file(self, file_path: Path) -> tuple:
        """
        Compute file hashes.

        Args:
            file_path: Path to file

        Returns:
            (sha256, sha1, md5) tuple
        """
        sha256 = hashlib.sha256()
        sha1 = hashlib.sha1()
        md5 = hashlib.md5()

        with open(file_path, 'rb') as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
                sha1.update(chunk)
                md5.update(chunk)

        return (
            sha256.hexdigest().lower(),
            sha1.hexdigest().lower(),
            md5.hexdigest().lower()
        )

    def _process_file(
        self,
        file_path: Path,
        source: str,
    ) -> Optional[str]:
        """
        Process a single file for collection.

        Args:
            file_path: Path to file
            source: Source name

        Returns:
            SHA256 hash if collected, None otherwise
        """
        self.stats.scanned += 1

        if not self._is_valid_executable(file_path):
            self.stats.invalid += 1
            return None

        # Compute hash
        sha256, sha1, md5 = self._hash_file(file_path)

        # Check for duplicate
        if sha256 in self.collected_hashes:
            self.stats.skipped += 1
            return None

        # Read file
        try:
            with open(file_path, 'rb') as f:
                data = f.read()
        except (OSError, IOError) as e:
            logger.debug(f"Failed to read {file_path}: {e}")
            self.stats.invalid += 1
            return None

        # Save sample
        output_path = self.output_dir / f"{sha256}.bin"
        with open(output_path, 'wb') as f:
            f.write(data)

        self.collected_hashes.add(sha256)
        self.stats.collected += 1
        self.stats.total_bytes += len(data)

        # Create and save metadata
        metadata = GoodwareMetadata(
            sha256=sha256,
            sha1=sha1,
            md5=md5,
            original_path=str(file_path),
            filename=file_path.name,
            file_type=self._detect_file_type(data[:64]) or "unknown",
            file_size=len(data),
            source=source,
            platform=self.platform,
            collected_time=datetime.now().isoformat(),
        )

        self._save_metadata(metadata)

        return sha256

    def _save_metadata(self, metadata: GoodwareMetadata) -> None:
        """Save sample metadata to JSON file."""
        meta_path = self.metadata_dir / f"{metadata.sha256}.json"
        with open(meta_path, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2)

    def _find_windows_sdk_paths(self) -> List[Path]:
        """Find Windows SDK installation paths."""
        paths = []

        # Check common locations
        program_files = [
            Path("C:/Program Files (x86)/Windows Kits"),
            Path("C:/Program Files/Windows Kits"),
        ]

        for base in program_files:
            if base.exists():
                for sdk_dir in base.glob("*"):
                    if sdk_dir.is_dir():
                        # Find bin directories
                        for arch_dir in sdk_dir.glob("bin/**/"):
                            paths.append(arch_dir)

                        # Find lib directories
                        for lib_dir in sdk_dir.glob("Lib/**/"):
                            paths.append(lib_dir)

        return paths

    def _find_python_stdlib_paths(self) -> List[Path]:
        """Find Python standard library paths."""
        paths = []

        # Get Python installation paths
        stdlib_path = Path(sys.prefix)

        if self.platform == "windows":
            # Windows: DLLs directory
            dll_dir = stdlib_path / "DLLs"
            if dll_dir.exists():
                paths.append(dll_dir)

            # Lib directory
            lib_dir = stdlib_path / "Lib"
            if lib_dir.exists():
                paths.append(lib_dir)

        else:
            # Unix-like: lib/pythonX.Y
            for version in ["3.11", "3.10", "3.9", "3.12"]:
                lib_dir = stdlib_path / "lib" / f"python{version}"
                if lib_dir.exists():
                    paths.append(lib_dir)
                    break

            # Also check lib-dynload
            for dynload in stdlib_path.glob("lib/python*/lib-dynload"):
                paths.append(dynload)

        return paths

    def _find_system_paths(self, source: TrustedSource) -> List[Path]:
        """Find system paths based on source."""
        paths = []

        if source == TrustedSource.SYSTEM32:
            if self.platform == "windows":
                system32 = Path("C:/Windows/System32")
                if system32.exists():
                    paths.append(system32)
        elif source == TrustedSource.USR_BIN:
            if self.platform in ("linux", "darwin"):
                for path in ["/usr/bin", "/usr/sbin", "/usr/lib"]:
                    if Path(path).exists():
                        paths.append(Path(path))
        elif source == TrustedSource.APPLICATIONS:
            if self.platform == "darwin":
                apps = Path("/Applications")
                if apps.exists():
                    paths.append(apps)
        elif source == TrustedSource.PROGRAM_FILES:
            if self.platform == "windows":
                for pf in ["C:/Program Files", "C:/Program Files (x86)"]:
                    if Path(pf).exists():
                        paths.append(Path(pf))

        return paths

    def collect_from_source(
        self,
        source: TrustedSource,
        max_samples: int = 500,
        recursive: bool = True,
    ) -> List[str]:
        """
        Collect samples from a trusted source.

        Args:
            source: Trusted source to collect from
            max_samples: Maximum number of samples to collect
            recursive: Whether to search recursively

        Returns:
            List of collected SHA256 hashes
        """
        logger.info(f"Collecting from {source.value}...")

        # Find paths for source
        if source == TrustedSource.WINDOWS_SDK:
            search_paths = self._find_windows_sdk_paths()
        elif source == TrustedSource.PYTHON_STDLIB:
            search_paths = self._find_python_stdlib_paths()
        else:
            search_paths = self._find_system_paths(source)

        if not search_paths:
            logger.warning(f"No paths found for {source.value}")
            return []

        collected = []
        source_name = source.value

        for search_path in search_paths:
            if len(collected) >= max_samples:
                break

            try:
                # Determine file patterns based on platform
                if self.platform == "windows":
                    patterns = ["*.exe", "*.dll", "*.sys"]
                elif self.platform == "darwin":
                    patterns = ["*"]  # Mach-O files often have no extension
                else:
                    patterns = ["*"]  # ELF files often have no extension

                for pattern in patterns:
                    if len(collected) >= max_samples:
                        break

                    if recursive:
                        files = search_path.rglob(pattern)
                    else:
                        files = search_path.glob(pattern)

                    for file_path in files:
                        if len(collected) >= max_samples:
                            break

                        try:
                            sha256 = self._process_file(file_path, source_name)
                            if sha256:
                                collected.append(sha256)

                                if len(collected) % 100 == 0:
                                    logger.info(f"Collected {len(collected)}/{max_samples} from {source_name}")

                        except (OSError, IOError) as e:
                            logger.debug(f"Error processing {file_path}: {e}")

            except (OSError, IOError) as e:
                logger.warning(f"Error accessing {search_path}: {e}")

        logger.info(f"Collected {len(collected)} samples from {source_name}")
        return collected

    def collect_all(
        self,
        max_per_source: int = 250,
    ) -> Dict[str, List[str]]:
        """
        Collect samples from all available trusted sources.

        Args:
            max_per_source: Maximum samples per source

        Returns:
            Dict mapping source name to list of collected hashes
        """
        results = {}

        # Determine available sources for platform
        if self.platform == "windows":
            sources = [
                TrustedSource.WINDOWS_SDK,
                TrustedSource.PYTHON_STDLIB,
                TrustedSource.SYSTEM32,
                TrustedSource.PROGRAM_FILES,
            ]
        elif self.platform == "darwin":
            sources = [
                TrustedSource.PYTHON_STDLIB,
                TrustedSource.USR_BIN,
                TrustedSource.APPLICATIONS,
            ]
        else:  # Linux
            sources = [
                TrustedSource.PYTHON_STDLIB,
                TrustedSource.USR_BIN,
            ]

        for source in sources:
            collected = self.collect_from_source(source, max_samples=max_per_source)
            results[source.value] = collected

        return results

    def print_stats(self) -> None:
        """Print collection statistics."""
        summary = self.stats.summary()
        print("\n" + "=" * 50)
        print("Goodware Collection Statistics")
        print("=" * 50)
        print(f"Files scanned:   {summary['scanned']}")
        print(f"Files collected: {summary['collected']}")
        print(f"Files skipped:   {summary['skipped']}")
        print(f"Invalid files:   {summary['invalid']}")
        print(f"Total bytes:     {summary['total_bytes']:,}")
        print(f"Total samples:   {len(self.collected_hashes)}")
        print("=" * 50 + "\n")


def main():
    """CLI entry point for goodware collection."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Collect goodware samples from trusted sources",
        prog="python -m src.data.goodware_collector"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command")

    # collect command
    collect_parser = subparsers.add_parser("collect", help="Collect samples")
    collect_parser.add_argument("--output", "-o", type=str, required=True,
                               help="Output directory for samples")
    collect_parser.add_argument("--count", "-n", type=int, default=500,
                               help="Maximum samples to collect")
    collect_parser.add_argument("--source", type=str,
                               choices=["windows_sdk", "python_stdlib", "system32",
                                       "usr_bin", "applications", "all"],
                               default="all",
                               help="Trusted source to collect from")

    args = parser.parse_args()

    if args.command == "collect":
        collector = GoodwareCollector(output_dir=args.output)

        if args.source == "all":
            collector.collect_all(max_per_source=args.count // 4)
        else:
            source = TrustedSource(args.source)
            collector.collect_from_source(source, max_samples=args.count)

        collector.print_stats()


if __name__ == "__main__":
    main()
