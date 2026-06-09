#!/usr/bin/env python3
"""
Goodware (Clean Sample) Acquisition Script.

Collects known-clean binary samples for training the Malware-SMELL model.
Sources:
- System binaries (Windows/Linux/macOS)
- Microsoft Office binaries
- Popular open-source software
- Signed binaries from trusted publishers

Usage:
    # Collect from local system
    python acquire_goodware.py --output data/goodware --source system --count 5000

    # Collect from multiple sources
    python acquire_goodware.py --output data/goodware --source all --count 10000

    # Verify signatures on collected files
    python acquire_goodware.py --output data/goodware --source system --verify-signatures
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import struct
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Windows system directories
WINDOWS_SYSTEM_DIRS = [
    r"C:\Windows\System32",
    r"C:\Windows\SysWOW64",
    r"C:\Windows\WinSxS",
]

WINDOWS_PROGRAM_DIRS = [
    os.environ.get("PROGRAMFILES", r"C:\Program Files"),
    os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
]

# Trusted Windows publishers
TRUSTED_WINDOWS_PUBLISHERS = [
    "Microsoft Corporation",
    "Microsoft Windows",
    "Google LLC",
    "Mozilla Corporation",
    "Adobe Inc.",
    "Oracle Corporation",
    "Apple Inc.",
    "Intel Corporation",
    "NVIDIA Corporation",
    "VMware, Inc.",
]

# Linux system directories
LINUX_SYSTEM_DIRS = [
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/usr/lib64",
    "/bin",
    "/sbin",
]

# macOS system directories
MACOS_SYSTEM_DIRS = [
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/Applications",
    "/System/Library",
]

# File extensions for each platform
WINDOWS_EXTENSIONS = {'.exe', '.dll', '.sys', '.ocx', '.cpl'}
LINUX_EXTENSIONS = {'.so', ''}  # Empty string for executables
MACOS_EXTENSIONS = {'.dylib', ''}

# Size limits
MIN_FILE_SIZE = 1024  # 1 KB minimum
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB maximum


@dataclass
class GoodwareMetadata:
    """Metadata for a clean sample."""
    sha256: str
    sha1: str = ""
    md5: str = ""
    file_size: int = 0
    file_type: str = ""
    original_path: str = ""
    original_name: str = ""
    is_signed: bool = False
    signer: str = ""
    platform: str = ""
    architecture: str = ""
    collection_time: str = ""


def compute_hashes(data: bytes) -> Tuple[str, str, str]:
    """Compute SHA256, SHA1, and MD5 hashes."""
    return (
        hashlib.sha256(data).hexdigest().lower(),
        hashlib.sha1(data).hexdigest().lower(),
        hashlib.md5(data).hexdigest().lower(),
    )


def detect_file_type(data: bytes) -> Tuple[str, str]:
    """
    Detect file type and architecture from magic bytes.

    Returns:
        (file_type, architecture)
    """
    if len(data) < 64:
        return "unknown", "unknown"

    # PE (Windows)
    if data[:2] == b'MZ':
        try:
            pe_offset = struct.unpack_from('<I', data, 0x3C)[0]
            if data[pe_offset:pe_offset+4] == b'PE\x00\x00':
                machine = struct.unpack_from('<H', data, pe_offset + 4)[0]
                if machine == 0x8664:
                    return "pe", "x64"
                elif machine == 0x014c:
                    return "pe", "x86"
                elif machine == 0xAA64:
                    return "pe", "arm64"
                return "pe", "unknown"
        except:
            pass
        return "pe", "unknown"

    # ELF (Linux)
    if data[:4] == b'\x7fELF':
        arch = data[4]  # EI_CLASS
        if arch == 1:
            return "elf", "x86"
        elif arch == 2:
            return "elf", "x64"
        return "elf", "unknown"

    # Mach-O (macOS)
    if data[:4] in (b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf',
                    b'\xce\xfa\xed\xfe', b'\xcf\xfa\xed\xfe'):
        # Check CPU type
        if data[:4] in (b'\xcf\xfa\xed\xfe', b'\xfe\xed\xfa\xcf'):
            return "macho", "x64"
        return "macho", "x86"

    # Universal binary
    if data[:4] == b'\xca\xfe\xba\xbe':
        return "macho_universal", "universal"

    return "unknown", "unknown"


def verify_pe_signature(file_path: str) -> Tuple[bool, str]:
    """
    Verify PE file digital signature (Windows only).

    Returns:
        (is_signed, signer_name)
    """
    if platform.system() != "Windows":
        return False, ""

    try:
        import ctypes
        from ctypes import wintypes

        TRUST_E_NOSIGNATURE = 0x800B0100
        TRUST_E_SUBJECT_NOT_TRUSTED = 0x800B0004
        TRUST_E_EXPLICIT_DISTRUST = 0x800B0111

        class WINTRUST_FILE_INFO(ctypes.Structure):
            _fields_ = [
                ("cbStruct", wintypes.DWORD),
                ("pcwszFilePath", wintypes.LPCWSTR),
                ("hFile", wintypes.HANDLE),
                ("pgKnownSubject", ctypes.c_void_p),
            ]

        class WINTRUST_DATA(ctypes.Structure):
            _fields_ = [
                ("cbStruct", wintypes.DWORD),
                ("pPolicyCallbackData", ctypes.c_void_p),
                ("pSIPClientData", ctypes.c_void_p),
                ("dwUIChoice", wintypes.DWORD),
                ("fdwRevocationChecks", wintypes.DWORD),
                ("dwUnionChoice", wintypes.DWORD),
                ("pFile", ctypes.POINTER(WINTRUST_FILE_INFO)),
                ("dwStateAction", wintypes.DWORD),
                ("hWVTStateData", wintypes.HANDLE),
                ("pwszURLReference", wintypes.LPCWSTR),
                ("dwProvFlags", wintypes.DWORD),
                ("dwUIContext", wintypes.DWORD),
            ]

        wintrust = ctypes.windll.wintrust
        crypt32 = ctypes.windll.crypt32

        WINTRUST_ACTION_GENERIC_VERIFY_V2 = ctypes.c_char_p(
            b'\x00\xAAC\xC6\x16\x32\x01\xD0C\x00\x80\xC7\x20\xF7\x01\x94'
        )

        file_info = WINTRUST_FILE_INFO()
        file_info.cbStruct = ctypes.sizeof(WINTRUST_FILE_INFO)
        file_info.pcwszFilePath = file_path
        file_info.hFile = None
        file_info.pgKnownSubject = None

        wintrust_data = WINTRUST_DATA()
        wintrust_data.cbStruct = ctypes.sizeof(WINTRUST_DATA)
        wintrust_data.dwUIChoice = 2  # WTD_UI_NONE
        wintrust_data.fdwRevocationChecks = 0
        wintrust_data.dwUnionChoice = 1  # WTD_CHOICE_FILE
        wintrust_data.pFile = ctypes.pointer(file_info)
        wintrust_data.dwStateAction = 0
        wintrust_data.dwProvFlags = 0

        result = wintrust.WinVerifyTrust(
            None,
            WINTRUST_ACTION_GENERIC_VERIFY_V2,
            ctypes.byref(wintrust_data)
        )

        if result == 0:
            # Get signer info using another API
            try:
                import subprocess
                sig_output = subprocess.run(
                    ["powershell", "-Command",
                     f"(Get-AuthenticodeSignature '{file_path}').SignerCertificate.Subject"],
                    capture_output=True, text=True, timeout=10
                )
                if sig_output.returncode == 0 and sig_output.stdout.strip():
                    subject = sig_output.stdout.strip()
                    # Extract CN from subject
                    for part in subject.split(','):
                        if part.strip().startswith('CN='):
                            return True, part.strip()[3:]
                    return True, subject[:100]
            except:
                pass
            return True, "Unknown Signer"

        return False, ""

    except Exception as e:
        logger.debug(f"Signature verification failed: {e}")
        return False, ""


def verify_elf_signature(file_path: str) -> Tuple[bool, str]:
    """
    Check ELF signature (Linux).

    Note: Most Linux binaries aren't signed. This checks for package manager signatures.
    """
    # Linux package signing is typically done at package level, not file level
    # For simplicity, we assume system binaries from standard directories are trusted
    return False, ""


def verify_macho_signature(file_path: str) -> Tuple[bool, str]:
    """
    Verify Mach-O code signature (macOS).
    """
    if platform.system() != "Darwin":
        return False, ""

    try:
        import subprocess
        result = subprocess.run(
            ["codesign", "-dv", file_path],
            capture_output=True, text=True, timeout=10
        )

        if result.returncode == 0:
            # Extract identifier
            for line in result.stderr.split('\n'):
                if line.startswith('Authority='):
                    return True, line[10:]
            return True, "Apple Signed"

        return False, ""

    except Exception as e:
        logger.debug(f"Codesign verification failed: {e}")
        return False, ""


class GoodwareAcquirer:
    """
    Collects clean binary samples from trusted sources.

    Features:
    - Multi-platform support (Windows/Linux/macOS)
    - Signature verification
    - Deduplication
    - Metadata collection
    """

    def __init__(
        self,
        output_dir: str,
        verify_signatures: bool = False,
    ):
        """
        Initialize the acquirer.

        Args:
            output_dir: Directory to save samples
            verify_signatures: Whether to verify digital signatures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(exist_ok=True)

        self.verify_signatures = verify_signatures
        self.platform = platform.system()

        # Track collected samples
        self.collected: Set[str] = set()
        self._load_existing_samples()

        # Statistics
        self.stats = {
            "scanned": 0,
            "collected": 0,
            "skipped_size": 0,
            "skipped_type": 0,
            "skipped_duplicate": 0,
            "signed": 0,
            "total_bytes": 0,
        }

    def _load_existing_samples(self) -> None:
        """Load list of already collected samples."""
        for file in self.output_dir.glob("*.bin"):
            sha256 = file.stem
            if len(sha256) == 64:
                self.collected.add(sha256.lower())

        logger.info(f"Found {len(self.collected)} existing samples")

    def _get_system_dirs(self) -> List[str]:
        """Get system directories for current platform."""
        if self.platform == "Windows":
            dirs = WINDOWS_SYSTEM_DIRS + WINDOWS_PROGRAM_DIRS
        elif self.platform == "Darwin":
            dirs = MACOS_SYSTEM_DIRS
        else:
            dirs = LINUX_SYSTEM_DIRS

        return [d for d in dirs if os.path.exists(d)]

    def _get_valid_extensions(self) -> Set[str]:
        """Get valid file extensions for current platform."""
        if self.platform == "Windows":
            return WINDOWS_EXTENSIONS
        elif self.platform == "Darwin":
            return MACOS_EXTENSIONS
        else:
            return LINUX_EXTENSIONS

    def _is_valid_binary(self, file_path: Path, data: bytes) -> bool:
        """Check if file is a valid binary."""
        # Size check
        size = len(data)
        if size < MIN_FILE_SIZE or size > MAX_FILE_SIZE:
            self.stats["skipped_size"] += 1
            return False

        # Extension check
        valid_extensions = self._get_valid_extensions()
        if valid_extensions and file_path.suffix.lower() not in valid_extensions:
            # For Linux/macOS, also check files without extension
            if '' not in valid_extensions:
                self.stats["skipped_type"] += 1
                return False

        # Magic bytes check
        file_type, _ = detect_file_type(data)

        if self.platform == "Windows" and file_type != "pe":
            self.stats["skipped_type"] += 1
            return False
        elif self.platform == "Linux" and file_type != "elf":
            self.stats["skipped_type"] += 1
            return False
        elif self.platform == "Darwin" and file_type not in ("macho", "macho_universal"):
            self.stats["skipped_type"] += 1
            return False

        return True

    def _verify_signature(self, file_path: str, file_type: str) -> Tuple[bool, str]:
        """Verify file signature based on type."""
        if not self.verify_signatures:
            return False, ""

        if file_type == "pe":
            return verify_pe_signature(file_path)
        elif file_type == "macho":
            return verify_macho_signature(file_path)
        elif file_type == "elf":
            return verify_elf_signature(file_path)

        return False, ""

    def collect_from_directory(
        self,
        directory: str,
        max_samples: int = 1000,
        recursive: bool = True
    ) -> List[GoodwareMetadata]:
        """
        Collect samples from a directory.

        Args:
            directory: Directory to scan
            max_samples: Maximum samples to collect
            recursive: Whether to scan subdirectories

        Returns:
            List of collected sample metadata
        """
        collected_metadata = []
        dir_path = Path(directory)

        if not dir_path.exists():
            logger.warning(f"Directory not found: {directory}")
            return collected_metadata

        logger.info(f"Scanning {directory}...")

        # Walk directory
        if recursive:
            file_iter = dir_path.rglob("*")
        else:
            file_iter = dir_path.glob("*")

        for file_path in file_iter:
            if len(collected_metadata) >= max_samples:
                break

            if not file_path.is_file():
                continue

            self.stats["scanned"] += 1

            try:
                # Read file
                data = file_path.read_bytes()

                # Validate
                if not self._is_valid_binary(file_path, data):
                    continue

                # Compute hashes
                sha256, sha1, md5 = compute_hashes(data)

                # Check for duplicates
                if sha256 in self.collected:
                    self.stats["skipped_duplicate"] += 1
                    continue

                # Detect type and architecture
                file_type, architecture = detect_file_type(data)

                # Verify signature
                is_signed, signer = self._verify_signature(str(file_path), file_type)

                if is_signed:
                    self.stats["signed"] += 1

                # Create metadata
                metadata = GoodwareMetadata(
                    sha256=sha256,
                    sha1=sha1,
                    md5=md5,
                    file_size=len(data),
                    file_type=file_type,
                    original_path=str(file_path),
                    original_name=file_path.name,
                    is_signed=is_signed,
                    signer=signer,
                    platform=self.platform,
                    architecture=architecture,
                    collection_time=datetime.now().isoformat(),
                )

                # Save sample
                output_path = self.output_dir / f"{sha256}.bin"
                output_path.write_bytes(data)

                # Save metadata
                self._save_metadata(metadata)

                self.collected.add(sha256)
                collected_metadata.append(metadata)
                self.stats["collected"] += 1
                self.stats["total_bytes"] += len(data)

                if self.stats["collected"] % 100 == 0:
                    logger.info(f"Collected {self.stats['collected']} samples...")

            except (PermissionError, OSError) as e:
                logger.debug(f"Skipping {file_path}: {e}")
                continue

        return collected_metadata

    def collect_from_system(
        self,
        max_samples: int = 5000
    ) -> List[GoodwareMetadata]:
        """
        Collect samples from system directories.

        Args:
            max_samples: Maximum samples to collect

        Returns:
            List of collected sample metadata
        """
        collected_metadata = []
        samples_per_dir = max_samples // max(len(self._get_system_dirs()), 1)

        for directory in self._get_system_dirs():
            remaining = max_samples - len(collected_metadata)
            if remaining <= 0:
                break

            target = min(samples_per_dir, remaining)
            metadata = self.collect_from_directory(directory, target, recursive=True)
            collected_metadata.extend(metadata)

        return collected_metadata

    def collect_office_binaries(
        self,
        max_samples: int = 500
    ) -> List[GoodwareMetadata]:
        """
        Collect Microsoft Office binaries (Windows only).

        Args:
            max_samples: Maximum samples to collect

        Returns:
            List of collected sample metadata
        """
        if self.platform != "Windows":
            logger.warning("Office binary collection only supported on Windows")
            return []

        office_dirs = [
            r"C:\Program Files\Microsoft Office",
            r"C:\Program Files (x86)\Microsoft Office",
            r"C:\Program Files\Common Files\Microsoft Shared",
        ]

        collected_metadata = []

        for directory in office_dirs:
            if os.path.exists(directory):
                remaining = max_samples - len(collected_metadata)
                if remaining <= 0:
                    break

                metadata = self.collect_from_directory(directory, remaining)
                collected_metadata.extend(metadata)

        return collected_metadata

    def _save_metadata(self, metadata: GoodwareMetadata) -> None:
        """Save sample metadata to JSON file."""
        metadata_path = self.metadata_dir / f"{metadata.sha256}.json"

        with open(metadata_path, 'w') as f:
            json.dump({
                "sha256": metadata.sha256,
                "sha1": metadata.sha1,
                "md5": metadata.md5,
                "file_size": metadata.file_size,
                "file_type": metadata.file_type,
                "original_path": metadata.original_path,
                "original_name": metadata.original_name,
                "is_signed": metadata.is_signed,
                "signer": metadata.signer,
                "platform": metadata.platform,
                "architecture": metadata.architecture,
                "collection_time": metadata.collection_time,
                "label": "goodware",
            }, f, indent=2)

    def print_stats(self) -> None:
        """Print collection statistics."""
        print("\n" + "=" * 50)
        print("Goodware Collection Statistics")
        print("=" * 50)
        print(f"Files scanned:      {self.stats['scanned']}")
        print(f"Samples collected:  {self.stats['collected']}")
        print(f"Signed samples:     {self.stats['signed']}")
        print(f"Skipped (size):     {self.stats['skipped_size']}")
        print(f"Skipped (type):     {self.stats['skipped_type']}")
        print(f"Skipped (duplicate):{self.stats['skipped_duplicate']}")
        print(f"Total bytes:        {self.stats['total_bytes']:,}")
        print(f"Total in directory: {len(self.collected)}")
        print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Collect clean binary samples for ML training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Collect from system directories
    python acquire_goodware.py --output data/goodware --source system --count 5000

    # Collect from custom directory
    python acquire_goodware.py --output data/goodware --source custom --directory /path/to/apps --count 1000

    # Collect with signature verification (Windows)
    python acquire_goodware.py --output data/goodware --source system --verify-signatures

    # Collect Office binaries (Windows)
    python acquire_goodware.py --output data/goodware --source office --count 500

Sources:
    system  - System directories (Platform-specific)
    office  - Microsoft Office binaries (Windows only)
    custom  - Custom directory (use --directory)
    all     - All available sources
        """
    )

    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory for samples")
    parser.add_argument("--source", type=str, default="system",
                        choices=["system", "office", "custom", "all"],
                        help="Source to collect from")
    parser.add_argument("--directory", type=str,
                        help="Custom directory to collect from")
    parser.add_argument("--count", "-n", type=int, default=5000,
                        help="Number of samples to collect")
    parser.add_argument("--verify-signatures", action="store_true",
                        help="Verify digital signatures")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Don't scan subdirectories")

    args = parser.parse_args()

    if args.source == "custom" and not args.directory:
        logger.error("--directory required when using custom source")
        sys.exit(1)

    acquirer = GoodwareAcquirer(
        output_dir=args.output,
        verify_signatures=args.verify_signatures,
    )

    collected_metadata = []

    if args.source == "system":
        collected_metadata = acquirer.collect_from_system(args.count)

    elif args.source == "office":
        collected_metadata = acquirer.collect_office_binaries(args.count)

    elif args.source == "custom":
        collected_metadata = acquirer.collect_from_directory(
            args.directory,
            args.count,
            recursive=not args.no_recursive
        )

    elif args.source == "all":
        # Collect from all sources
        remaining = args.count

        # System binaries (70%)
        system_count = int(remaining * 0.7)
        system_metadata = acquirer.collect_from_system(system_count)
        collected_metadata.extend(system_metadata)

        # Office binaries (30%)
        remaining = args.count - len(collected_metadata)
        if remaining > 0:
            office_metadata = acquirer.collect_office_binaries(remaining)
            collected_metadata.extend(office_metadata)

    acquirer.print_stats()

    # Save manifest
    if collected_metadata:
        manifest_path = Path(args.output) / "goodware_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump([{
                "sha256": m.sha256,
                "name": m.original_name,
                "file_type": m.file_type,
                "is_signed": m.is_signed,
                "signer": m.signer,
            } for m in collected_metadata], f, indent=2)

        logger.info(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
