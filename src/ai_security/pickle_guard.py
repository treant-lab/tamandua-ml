"""
Pickle Security Scanner.

Detects code execution exploits in pickle files (.pkl, .pt, .pth) without
executing the pickle bytecode. Uses dual-layer detection:
1. Fickling ML-safe allowlist validation
2. Custom opcode blacklist for GLOBAL/STACK_GLOBAL/INST

Never calls pickle.load() - only safe symbolic analysis.
"""

from __future__ import annotations

import base64
import io
import os
import re
import tempfile
import time
import zipfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import pickletools
import py7zr
import structlog

# Optional fickling import with fallback
try:
    import fickling
    from fickling.analysis import check_safety
    FICKLING_AVAILABLE = True
except ImportError:
    FICKLING_AVAILABLE = False

logger = structlog.get_logger()


class PickleThreatCategory(str, Enum):
    DANGEROUS_IMPORT = "dangerous_import"
    IMPORT_VIOLATION = "import_violation"
    OBFUSCATION = "obfuscation"
    MALFORMED = "malformed"


@dataclass
class PickleThreat:
    """A single detected threat in a pickle file."""
    type: str  # PickleThreatCategory value
    description: str
    confidence: float  # 0.0 - 1.0
    technique_id: str
    module: str = ""
    function: str = ""
    position: int = 0


@dataclass
class PickleScanResult:
    """Result of scanning a pickle file."""
    safe: bool
    threats: List[PickleThreat]
    risk_score: float  # 0.0 - 1.0
    scan_time_ms: float = 0.0
    file_path: str = ""
    nested_files_scanned: int = 0


# Dangerous imports blacklist (from RESEARCH.md)
DANGEROUS_IMPORTS = {
    # Code execution
    ("builtins", "eval"), ("builtins", "exec"), ("builtins", "compile"),
    ("builtins", "__import__"), ("importlib", "import_module"),
    # OS commands (including platform-specific aliases)
    ("os", "system"), ("os", "popen"), ("os", "execl"), ("os", "execv"),
    ("os", "execle"), ("os", "execve"), ("os", "execlp"), ("os", "execvp"),
    ("os", "spawnl"), ("os", "spawnle"), ("os", "spawnlp"), ("os", "spawnlpe"),
    ("os", "spawnv"), ("os", "spawnve"), ("os", "spawnvp"), ("os", "spawnvpe"),
    # Platform-specific os module aliases (nt=Windows, posix=Unix/Linux)
    ("nt", "system"), ("nt", "popen"), ("nt", "execl"), ("nt", "execv"),
    ("nt", "spawnl"), ("nt", "spawnle"), ("nt", "spawnlp"), ("nt", "spawnlpe"),
    ("nt", "spawnv"), ("nt", "spawnve"), ("nt", "spawnvp"), ("nt", "spawnvpe"),
    ("posix", "system"), ("posix", "popen"), ("posix", "execl"), ("posix", "execv"),
    ("posix", "spawnl"), ("posix", "spawnle"), ("posix", "spawnlp"), ("posix", "spawnlpe"),
    ("posix", "spawnv"), ("posix", "spawnve"), ("posix", "spawnvp"), ("posix", "spawnvpe"),
    ("subprocess", "Popen"), ("subprocess", "call"), ("subprocess", "run"),
    ("subprocess", "check_call"), ("subprocess", "check_output"),
    # Network
    ("socket", "socket"), ("urllib.request", "urlopen"), ("requests", "get"),
    # File system destruction
    ("shutil", "rmtree"), ("os", "remove"), ("os", "rmdir"), ("os", "unlink"),
    # Obfuscation helpers
    ("code", "compile_command"), ("codeop", "compile_command"),
    ("marshal", "loads"),
    # Pickle re-execution (nested attack)
    ("pickle", "loads"), ("_pickle", "loads"),
}

# Pickle protocol signatures for base64 detection
PICKLE_SIGNATURES = [b'\x80\x03', b'\x80\x04', b'\x80\x05']


def _parse_global_arg(arg: str) -> Tuple[str, str]:
    """Parse GLOBAL opcode argument into (module, function)."""
    # pickletools returns GLOBAL args in two formats:
    # 1. Newline-separated: "os\nsystem"
    # 2. Space-separated (processed): "os system"
    if '\n' in arg:
        parts = arg.split('\n')
        return (parts[0], parts[1] if len(parts) > 1 else "")
    elif ' ' in arg:
        parts = arg.split(' ', 1)
        return (parts[0], parts[1] if len(parts) > 1 else "")
    return (arg, "")


def _is_dangerous_import(module: str, function: str) -> bool:
    """Check if module.function is in the dangerous imports blacklist."""
    return (module, function) in DANGEROUS_IMPORTS


def detect_base64_pickle(data: bytes) -> Optional[bytes]:
    """
    Detect and extract base64-encoded pickle from binary data.
    Returns decoded pickle if found, else None.
    """
    # Try direct base64 decode
    try:
        decoded = base64.b64decode(data, validate=True)
        if any(decoded.startswith(sig) for sig in PICKLE_SIGNATURES):
            return decoded
    except Exception:
        pass

    # Search for base64 strings in text
    try:
        text = data.decode('utf-8', errors='ignore')
    except Exception:
        return None

    b64_pattern = re.compile(r'[A-Za-z0-9+/]{20,}={0,2}')
    for match in b64_pattern.finditer(text):
        try:
            decoded = base64.b64decode(match.group(), validate=True)
            if any(decoded.startswith(sig) for sig in PICKLE_SIGNATURES):
                return decoded
        except Exception:
            continue

    return None


class PickleGuard:
    """
    Pickle security scanner with dual-layer detection.

    Layer 1: Fickling ML-safe allowlist (if available)
    Layer 2: Custom opcode blacklist for GLOBAL/STACK_GLOBAL/INST

    Never executes pickle code - only safe symbolic analysis.
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        max_file_size_mb: int = 100,
        scan_archives: bool = True,
    ):
        self.risk_threshold = risk_threshold
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.scan_archives = scan_archives
        self._stats = {
            "total_scans": 0,
            "threats_detected": 0,
            "files_scanned": 0,
        }

        logger.info(
            "PickleGuard initialized",
            fickling_available=FICKLING_AVAILABLE,
            risk_threshold=risk_threshold,
            max_file_size_mb=max_file_size_mb,
        )

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    def scan_bytes(self, data: bytes, source_name: str = "<bytes>") -> PickleScanResult:
        """
        Scan pickle bytes for code execution exploits.

        Args:
            data: Raw pickle bytes
            source_name: Optional name for logging

        Returns:
            PickleScanResult with safety determination and detected threats
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        threats: List[PickleThreat] = []

        # Check for base64-wrapped pickle (recursive scan)
        nested_pickle = detect_base64_pickle(data)
        if nested_pickle:
            threats.append(PickleThreat(
                type=PickleThreatCategory.OBFUSCATION.value,
                description="Base64-encoded pickle detected - potential obfuscation",
                confidence=0.85,
                technique_id="PKL-OBF-B64",
            ))
            # Recursively scan the nested pickle
            nested_result = self.scan_bytes(nested_pickle, f"{source_name}:nested")
            threats.extend(nested_result.threats)

        # Layer 1: Fickling analysis (if available)
        if FICKLING_AVAILABLE:
            try:
                safety_result = check_safety(io.BytesIO(data))
                if not safety_result.is_likely_safe:
                    for finding in safety_result.findings:
                        threats.append(PickleThreat(
                            type=PickleThreatCategory.IMPORT_VIOLATION.value,
                            description=str(finding),
                            confidence=0.90,
                            technique_id="PKL-FIC-001",
                        ))
            except Exception as e:
                logger.warning("Fickling analysis failed", error=str(e), source=source_name)

        # Layer 2: Custom opcode blacklist
        # Track stack for STACK_GLOBAL opcode (pushes module/function from stack)
        stack = []
        try:
            for opcode, arg, pos in pickletools.genops(io.BytesIO(data)):
                # Track stack state for STACK_GLOBAL
                if opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINSTRING", "SHORT_BINSTRING"):
                    stack.append(str(arg) if arg else "")
                elif opcode.name in ("POP", "POP_MARK"):
                    if stack:
                        stack.pop()

                if opcode.name == "GLOBAL":
                    # GLOBAL has module and function in arg
                    module, function = _parse_global_arg(str(arg) if arg else "")
                    if _is_dangerous_import(module, function):
                        threats.append(PickleThreat(
                            type=PickleThreatCategory.DANGEROUS_IMPORT.value,
                            description=f"Dangerous import: {module}.{function}",
                            confidence=0.95,
                            technique_id="PKL-OP-GLOBAL",
                            module=module,
                            function=function,
                            position=pos,
                        ))
                elif opcode.name == "STACK_GLOBAL":
                    # STACK_GLOBAL pops function and module from stack
                    if len(stack) >= 2:
                        function = stack.pop()
                        module = stack.pop()
                        if _is_dangerous_import(module, function):
                            threats.append(PickleThreat(
                                type=PickleThreatCategory.DANGEROUS_IMPORT.value,
                                description=f"Dangerous import: {module}.{function}",
                                confidence=0.95,
                                technique_id="PKL-OP-STACK_GLOBAL",
                                module=module,
                                function=function,
                                position=pos,
                            ))
                elif opcode.name == "INST":
                    # INST opcode automatically calls the imported function
                    module, function = _parse_global_arg(str(arg) if arg else "")
                    if _is_dangerous_import(module, function):
                        threats.append(PickleThreat(
                            type=PickleThreatCategory.DANGEROUS_IMPORT.value,
                            description=f"INST opcode with dangerous import: {module}.{function}",
                            confidence=0.95,
                            technique_id="PKL-OP-INST",
                            module=module,
                            function=function,
                            position=pos,
                        ))
        except Exception as e:
            # Fail-closed: malformed pickle is treated as unsafe
            threats.append(PickleThreat(
                type=PickleThreatCategory.MALFORMED.value,
                description=f"Malformed pickle: {str(e)}",
                confidence=0.80,
                technique_id="PKL-MAL-001",
            ))

        # Calculate risk score
        risk_score = self._calculate_risk_score(threats)
        safe = risk_score < self.risk_threshold and len(threats) == 0

        elapsed_ms = (time.monotonic() - start) * 1000

        if threats:
            self._stats["threats_detected"] += len(threats)

        return PickleScanResult(
            safe=safe,
            threats=threats,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            file_path=source_name,
        )

    def scan_file(self, file_path: str) -> PickleScanResult:
        """
        Scan a pickle file or archive for code execution exploits.

        Handles:
        - Raw .pkl files
        - PyTorch .pt/.pth files (ZIP64 archives with data.pkl)
        - 7z compressed archives

        Args:
            file_path: Path to pickle file or archive

        Returns:
            PickleScanResult with aggregated threats from all nested files
        """
        start = time.monotonic()
        self._stats["files_scanned"] += 1
        threats: List[PickleThreat] = []
        nested_count = 0
        path = Path(file_path)

        if not path.exists():
            return PickleScanResult(
                safe=False,
                threats=[PickleThreat(
                    type=PickleThreatCategory.MALFORMED.value,
                    description=f"File not found: {file_path}",
                    confidence=1.0,
                    technique_id="PKL-ERR-NOTFOUND",
                )],
                risk_score=1.0,
                file_path=file_path,
            )

        # Check file size
        file_size = path.stat().st_size
        if file_size > self.max_file_size_bytes:
            return PickleScanResult(
                safe=False,
                threats=[PickleThreat(
                    type=PickleThreatCategory.MALFORMED.value,
                    description=f"File exceeds size limit: {file_size / (1024*1024):.1f}MB > {self.max_file_size_bytes / (1024*1024)}MB",
                    confidence=0.5,
                    technique_id="PKL-ERR-TOOLARGE",
                )],
                risk_score=0.5,
                file_path=file_path,
            )

        try:
            # Check if it's a ZIP archive (PyTorch .pt/.pth)
            if zipfile.is_zipfile(file_path):
                with zipfile.ZipFile(file_path, 'r') as zf:
                    for member in zf.namelist():
                        if member.endswith('.pkl') or '/data.pkl' in member or member == 'data.pkl':
                            nested_count += 1
                            try:
                                pickle_data = zf.read(member)
                                result = self.scan_bytes(pickle_data, f"{file_path}:{member}")
                                threats.extend(result.threats)
                            except Exception as e:
                                threats.append(PickleThreat(
                                    type=PickleThreatCategory.MALFORMED.value,
                                    description=f"Failed to read {member}: {str(e)}",
                                    confidence=0.6,
                                    technique_id="PKL-ERR-EXTRACT",
                                ))

            # Check if it's a 7z archive
            elif file_path.endswith('.7z') and self.scan_archives:
                try:
                    with py7zr.SevenZipFile(file_path, 'r') as szf:
                        for name, bio in szf.readall().items():
                            if name.endswith('.pkl'):
                                nested_count += 1
                                result = self.scan_bytes(bio.read(), f"{file_path}:{name}")
                                threats.extend(result.threats)
                except Exception as e:
                    threats.append(PickleThreat(
                        type=PickleThreatCategory.MALFORMED.value,
                        description=f"Failed to extract 7z archive: {str(e)}",
                        confidence=0.7,
                        technique_id="PKL-ERR-7Z",
                    ))

            # Raw pickle file
            else:
                with open(file_path, 'rb') as f:
                    data = f.read()
                result = self.scan_bytes(data, file_path)
                threats.extend(result.threats)

        except Exception as e:
            threats.append(PickleThreat(
                type=PickleThreatCategory.MALFORMED.value,
                description=f"Failed to read file: {str(e)}",
                confidence=0.8,
                technique_id="PKL-ERR-READ",
            ))

        risk_score = self._calculate_risk_score(threats)
        safe = risk_score < self.risk_threshold and len(threats) == 0
        elapsed_ms = (time.monotonic() - start) * 1000

        return PickleScanResult(
            safe=safe,
            threats=threats,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            file_path=file_path,
            nested_files_scanned=nested_count,
        )

    def _calculate_risk_score(self, threats: List[PickleThreat]) -> float:
        """Calculate aggregate risk score from threats."""
        if not threats:
            return 0.0
        safe_prob = 1.0
        for t in threats:
            safe_prob *= (1.0 - t.confidence)
        return min(round(1.0 - safe_prob, 4), 1.0)


# Singleton pattern
_pickle_guard: Optional[PickleGuard] = None


def get_pickle_guard() -> PickleGuard:
    """Get or create the PickleGuard singleton."""
    global _pickle_guard
    if _pickle_guard is None:
        _pickle_guard = PickleGuard()
    return _pickle_guard
