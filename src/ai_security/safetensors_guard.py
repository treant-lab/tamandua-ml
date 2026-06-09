"""
Safetensors Security Scanner.

Validates safetensors file integrity, extracts metadata, and detects corruption
or DoS risks. Never loads tensor data - only safe header analysis.

Safetensors is inherently safe (no code execution), but files can be:
- Corrupted (truncated, invalid offsets)
- Malformed (invalid JSON header, encoding errors)
- DoS vectors (oversized headers or metadata)
"""

from __future__ import annotations

import json
import os
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import reduce
from pathlib import Path
from typing import Dict, List, Optional, Any

from safetensors import safe_open
import structlog

logger = structlog.get_logger()


class SafetensorsThreatCategory(str, Enum):
    """Categories of threats detected in safetensors files."""
    CORRUPTION = "corruption"
    MALFORMED = "malformed"
    SUSPICIOUS_METADATA = "suspicious_metadata"
    DOS_RISK = "dos_risk"


@dataclass
class SafetensorsThreat:
    """A single detected threat in a safetensors file."""
    type: str  # SafetensorsThreatCategory value
    description: str
    confidence: float  # 0.0 - 1.0
    technique_id: str
    field: str = ""  # Metadata field name if applicable


@dataclass
class TensorInfo:
    """Metadata for a single tensor in a safetensors file."""
    name: str
    dtype: str  # F16, F32, BF16, etc.
    shape: List[int]
    size_bytes: int


@dataclass
class SafetensorsScanResult:
    """Result of scanning a safetensors file."""
    valid: bool
    threats: List[SafetensorsThreat]
    risk_score: float  # 0.0 - 1.0
    scan_time_ms: float = 0.0
    file_path: str = ""
    tensor_count: int = 0
    total_parameters: int = 0
    metadata: Optional[Dict[str, str]] = None
    tensors: Optional[List[TensorInfo]] = field(default_factory=list)


# Error mapping from safetensors library exceptions to threat types
# Based on https://docs.rs/safetensors/latest/safetensors/tensor/enum.SafeTensorError.html
# Order matters - more specific patterns should come first
ERROR_MAP = {
    # Specific library error patterns (most specific first)
    "InvalidHeaderLength": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-TRUNCATED", 0.95),
    "HeaderTooSmall": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-TRUNCATED", 0.95),
    "HeaderTooLarge": (SafetensorsThreatCategory.DOS_RISK.value, "SAFE-DOS-HEADER", 0.90),
    "MetadataIncompleteBuffer": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-INCOMPLETE", 0.95),
    "InvalidHeaderDeserialization": (SafetensorsThreatCategory.MALFORMED.value, "SAFE-ERR-JSON", 0.90),
    "InvalidOffset": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-OFFSET", 0.95),
    "ValidationOverflow": (SafetensorsThreatCategory.MALFORMED.value, "SAFE-ERR-OVERFLOW", 0.95),
    # Generic patterns (less specific, checked last)
    "truncated": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-TRUNCATED", 0.95),
    "buffer": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-BUFFER", 0.90),
    "json": (SafetensorsThreatCategory.MALFORMED.value, "SAFE-ERR-JSON", 0.90),
    "invalid": (SafetensorsThreatCategory.MALFORMED.value, "SAFE-ERR-INVALID", 0.85),
    "header": (SafetensorsThreatCategory.CORRUPTION.value, "SAFE-ERR-HEADER", 0.90),
}

# DoS detection thresholds
MAX_HEADER_SIZE_DEFAULT = 10 * 1024 * 1024    # 10MB header = suspicious
MAX_METADATA_SIZE_DEFAULT = 1 * 1024 * 1024   # 1MB metadata = suspicious
LIBRARY_HEADER_LIMIT = 100 * 1024 * 1024      # 100MB (library limit)


def _map_error_to_threat(error_msg: str) -> SafetensorsThreat:
    """
    Map safetensors library error to a threat.

    Searches error message for known patterns and returns appropriate threat.
    """
    error_lower = error_msg.lower()

    for key, (category, technique, confidence) in ERROR_MAP.items():
        if key.lower() in error_lower:
            return SafetensorsThreat(
                type=category,
                description=error_msg,
                confidence=confidence,
                technique_id=technique,
            )

    # Default for unknown errors
    return SafetensorsThreat(
        type=SafetensorsThreatCategory.MALFORMED.value,
        description=f"Unknown error: {error_msg}",
        confidence=0.8,
        technique_id="SAFE-ERR-UNKNOWN",
    )


def _calculate_tensor_size_bytes(dtype: str, shape: List[int]) -> int:
    """Calculate tensor size in bytes from dtype and shape."""
    # Dtype to bytes mapping
    dtype_sizes = {
        "F64": 8, "I64": 8, "U64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
        "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
    }

    # Calculate element count
    num_elements = reduce(lambda x, y: x * y, shape, 1)

    # Get dtype size (default to 4 bytes if unknown)
    dtype_upper = dtype.upper()
    bytes_per_element = dtype_sizes.get(dtype_upper, 4)

    return num_elements * bytes_per_element


class SafetensorsGuard:
    """
    Safetensors security scanner for file integrity and metadata extraction.

    Validates safetensors file structure, detects corruption, extracts metadata,
    and flags DoS risks (oversized headers/metadata).

    Never loads tensor data - only safe header analysis.
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        max_file_size_mb: int = 10000,  # 10GB for large models
        max_header_size_mb: int = 10,   # 10MB header = DoS risk
        max_metadata_size_mb: int = 1,  # 1MB metadata = suspicious
    ):
        self.risk_threshold = risk_threshold
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.max_header_size_bytes = max_header_size_mb * 1024 * 1024
        self.max_metadata_size_bytes = max_metadata_size_mb * 1024 * 1024
        self._stats = {
            "total_scans": 0,
            "threats_detected": 0,
            "files_scanned": 0,
        }

        logger.info(
            "SafetensorsGuard initialized",
            risk_threshold=risk_threshold,
            max_file_size_mb=max_file_size_mb,
            max_header_size_mb=max_header_size_mb,
            max_metadata_size_mb=max_metadata_size_mb,
        )

    @property
    def stats(self) -> dict:
        """Get statistics dictionary."""
        return dict(self._stats)

    def scan_file(self, file_path: str) -> SafetensorsScanResult:
        """
        Scan a safetensors file for integrity and extract metadata.

        Args:
            file_path: Path to safetensors file

        Returns:
            SafetensorsScanResult with validation result and metadata
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        self._stats["files_scanned"] += 1
        threats: List[SafetensorsThreat] = []
        tensors: List[TensorInfo] = []
        tensor_count = 0
        total_parameters = 0
        metadata: Optional[Dict[str, str]] = None

        path = Path(file_path)

        # Check file exists
        if not path.exists():
            return SafetensorsScanResult(
                valid=False,
                threats=[SafetensorsThreat(
                    type=SafetensorsThreatCategory.MALFORMED.value,
                    description=f"File not found: {file_path}",
                    confidence=1.0,
                    technique_id="SAFE-ERR-NOTFOUND",
                )],
                risk_score=1.0,
                file_path=file_path,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Check file size
        try:
            file_size = path.stat().st_size
        except OSError as e:
            return SafetensorsScanResult(
                valid=False,
                threats=[SafetensorsThreat(
                    type=SafetensorsThreatCategory.MALFORMED.value,
                    description=f"Cannot read file: {str(e)}",
                    confidence=1.0,
                    technique_id="SAFE-ERR-IO",
                )],
                risk_score=1.0,
                file_path=file_path,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Check for empty file
        if file_size == 0:
            return SafetensorsScanResult(
                valid=False,
                threats=[SafetensorsThreat(
                    type=SafetensorsThreatCategory.CORRUPTION.value,
                    description="Empty file - no safetensors data",
                    confidence=1.0,
                    technique_id="SAFE-ERR-EMPTY",
                )],
                risk_score=1.0,
                file_path=file_path,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Check file size limit
        if file_size > self.max_file_size_bytes:
            threats.append(SafetensorsThreat(
                type=SafetensorsThreatCategory.DOS_RISK.value,
                description=f"File size {file_size / (1024*1024):.1f}MB exceeds limit",
                confidence=0.6,
                technique_id="SAFE-DOS-FILESIZE",
            ))

        # Read header size first for DoS detection
        try:
            with open(file_path, 'rb') as f:
                header_size_bytes = f.read(8)
                if len(header_size_bytes) < 8:
                    return SafetensorsScanResult(
                        valid=False,
                        threats=[SafetensorsThreat(
                            type=SafetensorsThreatCategory.CORRUPTION.value,
                            description="File too small - truncated header size field",
                            confidence=0.95,
                            technique_id="SAFE-ERR-TRUNCATED",
                        )],
                        risk_score=0.95,
                        file_path=file_path,
                        scan_time_ms=round((time.monotonic() - start) * 1000, 2),
                    )

                header_size = struct.unpack('<Q', header_size_bytes)[0]

                # Check header size for DoS
                if header_size > self.max_header_size_bytes:
                    threats.append(SafetensorsThreat(
                        type=SafetensorsThreatCategory.DOS_RISK.value,
                        description=f"Header size {header_size / (1024*1024):.1f}MB exceeds 10MB threshold",
                        confidence=0.85,
                        technique_id="SAFE-DOS-HEADER",
                    ))
                    # If header is massively oversized, don't try to parse
                    if header_size > LIBRARY_HEADER_LIMIT:
                        self._stats["threats_detected"] += len(threats)
                        return SafetensorsScanResult(
                            valid=False,
                            threats=threats,
                            risk_score=self._calculate_risk_score(threats),
                            file_path=file_path,
                            scan_time_ms=round((time.monotonic() - start) * 1000, 2),
                        )

        except Exception as e:
            return SafetensorsScanResult(
                valid=False,
                threats=[_map_error_to_threat(str(e))],
                risk_score=0.9,
                file_path=file_path,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Use safetensors library for validation and metadata extraction
        try:
            with safe_open(file_path, framework="pt") as f:
                # Get tensor names
                tensor_names = list(f.keys())
                tensor_count = len(tensor_names)

                # Get user-defined metadata
                metadata = f.metadata()

                # Check metadata size
                if metadata:
                    metadata_size = sum(len(k) + len(v) for k, v in metadata.items())
                    if metadata_size > self.max_metadata_size_bytes:
                        threats.append(SafetensorsThreat(
                            type=SafetensorsThreatCategory.SUSPICIOUS_METADATA.value,
                            description=f"Metadata size {metadata_size / 1024:.1f}KB exceeds 1MB threshold",
                            confidence=0.75,
                            technique_id="SAFE-META-LARGE",
                        ))

                # Extract tensor info
                for name in tensor_names:
                    slice_info = f.get_slice(name)
                    shape = list(slice_info.get_shape())
                    dtype = str(slice_info.get_dtype())

                    # Calculate parameter count (elements in tensor)
                    param_count = reduce(lambda x, y: x * y, shape, 1)
                    total_parameters += param_count

                    # Calculate size in bytes
                    size_bytes = _calculate_tensor_size_bytes(dtype, shape)

                    tensors.append(TensorInfo(
                        name=name,
                        dtype=dtype,
                        shape=shape,
                        size_bytes=size_bytes,
                    ))

        except Exception as e:
            error_msg = str(e)
            threat = _map_error_to_threat(error_msg)
            threats.append(threat)

            self._stats["threats_detected"] += len(threats)
            return SafetensorsScanResult(
                valid=False,
                threats=threats,
                risk_score=self._calculate_risk_score(threats),
                file_path=file_path,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Calculate final results
        risk_score = self._calculate_risk_score(threats)
        valid = risk_score < self.risk_threshold and not any(
            t.type in (SafetensorsThreatCategory.CORRUPTION.value,
                      SafetensorsThreatCategory.MALFORMED.value)
            for t in threats
        )

        if threats:
            self._stats["threats_detected"] += len(threats)

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "Safetensors scan complete",
            valid=valid,
            threat_count=len(threats),
            risk_score=round(risk_score, 4),
            tensor_count=tensor_count,
            total_parameters=total_parameters,
            file_path=file_path,
        )

        return SafetensorsScanResult(
            valid=valid,
            threats=threats,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            file_path=file_path,
            tensor_count=tensor_count,
            total_parameters=total_parameters,
            metadata=metadata,
            tensors=tensors,
        )

    def scan_bytes(self, data: bytes, source_name: str = "<bytes>") -> SafetensorsScanResult:
        """
        Scan safetensors from bytes without creating a temp file.

        Parses header JSON directly for header-only validation without loading tensors.

        Args:
            data: Raw safetensors bytes
            source_name: Name to use in result (default: "<bytes>")

        Returns:
            SafetensorsScanResult with validation result
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        threats: List[SafetensorsThreat] = []
        tensors: List[TensorInfo] = []
        tensor_count = 0
        total_parameters = 0
        metadata: Optional[Dict[str, str]] = None

        # Check minimum size
        if len(data) < 8:
            return SafetensorsScanResult(
                valid=False,
                threats=[SafetensorsThreat(
                    type=SafetensorsThreatCategory.CORRUPTION.value,
                    description="Data too small - missing header size field",
                    confidence=0.95,
                    technique_id="SAFE-ERR-TRUNCATED",
                )],
                risk_score=0.95,
                file_path=source_name,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Read header size for DoS detection
        header_size = struct.unpack('<Q', data[:8])[0]

        if header_size > self.max_header_size_bytes:
            threats.append(SafetensorsThreat(
                type=SafetensorsThreatCategory.DOS_RISK.value,
                description=f"Header size {header_size / (1024*1024):.1f}MB exceeds 10MB threshold",
                confidence=0.85,
                technique_id="SAFE-DOS-HEADER",
            ))

            if header_size > LIBRARY_HEADER_LIMIT:
                self._stats["threats_detected"] += len(threats)
                return SafetensorsScanResult(
                    valid=False,
                    threats=threats,
                    risk_score=self._calculate_risk_score(threats),
                    file_path=source_name,
                    scan_time_ms=round((time.monotonic() - start) * 1000, 2),
                )

        # Parse header JSON directly (no library function for header-only bytes parsing)
        try:
            # Check if we have enough data for the header
            if len(data) < 8 + header_size:
                return SafetensorsScanResult(
                    valid=False,
                    threats=[SafetensorsThreat(
                        type=SafetensorsThreatCategory.CORRUPTION.value,
                        description=f"Truncated header - expected {header_size} bytes, got {len(data) - 8}",
                        confidence=0.95,
                        technique_id="SAFE-ERR-TRUNCATED",
                    )],
                    risk_score=0.95,
                    file_path=source_name,
                    scan_time_ms=round((time.monotonic() - start) * 1000, 2),
                )

            # Parse header JSON
            header_json = data[8:8 + header_size]
            try:
                header_data = json.loads(header_json.decode('utf-8'))
            except UnicodeDecodeError as e:
                return SafetensorsScanResult(
                    valid=False,
                    threats=[SafetensorsThreat(
                        type=SafetensorsThreatCategory.MALFORMED.value,
                        description=f"Invalid header encoding: {str(e)}",
                        confidence=0.90,
                        technique_id="SAFE-ERR-ENCODING",
                    )],
                    risk_score=0.90,
                    file_path=source_name,
                    scan_time_ms=round((time.monotonic() - start) * 1000, 2),
                )
            except json.JSONDecodeError as e:
                return SafetensorsScanResult(
                    valid=False,
                    threats=[SafetensorsThreat(
                        type=SafetensorsThreatCategory.MALFORMED.value,
                        description=f"Invalid header JSON: {str(e)}",
                        confidence=0.90,
                        technique_id="SAFE-ERR-JSON",
                    )],
                    risk_score=0.90,
                    file_path=source_name,
                    scan_time_ms=round((time.monotonic() - start) * 1000, 2),
                )

            # Extract metadata if present (stored under __metadata__ key)
            if "__metadata__" in header_data:
                metadata = header_data.pop("__metadata__")
                if metadata:
                    metadata_size = sum(len(str(k)) + len(str(v)) for k, v in metadata.items())
                    if metadata_size > self.max_metadata_size_bytes:
                        threats.append(SafetensorsThreat(
                            type=SafetensorsThreatCategory.SUSPICIOUS_METADATA.value,
                            description=f"Metadata size {metadata_size / 1024:.1f}KB exceeds 1MB threshold",
                            confidence=0.75,
                            technique_id="SAFE-META-LARGE",
                        ))

            # Process tensor info from header
            for name, info in header_data.items():
                if name == "__metadata__":
                    continue

                # Header format: {"dtype": "F32", "shape": [10, 10], "data_offsets": [0, 400]}
                dtype = str(info.get('dtype', 'F32'))
                shape = list(info.get('shape', []))

                param_count = reduce(lambda x, y: x * y, shape, 1)
                total_parameters += param_count
                tensor_count += 1

                size_bytes = _calculate_tensor_size_bytes(dtype, shape)

                tensors.append(TensorInfo(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    size_bytes=size_bytes,
                ))

        except Exception as e:
            error_msg = str(e)
            threat = _map_error_to_threat(error_msg)
            threats.append(threat)

            self._stats["threats_detected"] += len(threats)
            return SafetensorsScanResult(
                valid=False,
                threats=threats,
                risk_score=self._calculate_risk_score(threats),
                file_path=source_name,
                scan_time_ms=round((time.monotonic() - start) * 1000, 2),
            )

        # Calculate final results
        risk_score = self._calculate_risk_score(threats)
        valid = risk_score < self.risk_threshold and not any(
            t.type in (SafetensorsThreatCategory.CORRUPTION.value,
                      SafetensorsThreatCategory.MALFORMED.value)
            for t in threats
        )

        if threats:
            self._stats["threats_detected"] += len(threats)

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "Safetensors bytes scan complete",
            valid=valid,
            threat_count=len(threats),
            tensor_count=tensor_count,
            source=source_name,
        )

        return SafetensorsScanResult(
            valid=valid,
            threats=threats,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            file_path=source_name,
            tensor_count=tensor_count,
            total_parameters=total_parameters,
            metadata=metadata,
            tensors=tensors,
        )

    def _calculate_risk_score(self, threats: List[SafetensorsThreat]) -> float:
        """
        Calculate aggregate risk score from threats.

        Uses complement-product formula: 1 - product(1 - confidence)
        This ensures multiple medium-confidence threats produce high risk.
        """
        if not threats:
            return 0.0

        safe_prob = 1.0
        for t in threats:
            safe_prob *= (1.0 - t.confidence)

        return min(round(1.0 - safe_prob, 4), 1.0)


# Singleton pattern
_safetensors_guard: Optional[SafetensorsGuard] = None


def get_safetensors_guard() -> SafetensorsGuard:
    """Get or create the SafetensorsGuard singleton."""
    global _safetensors_guard
    if _safetensors_guard is None:
        _safetensors_guard = SafetensorsGuard()
    return _safetensors_guard
