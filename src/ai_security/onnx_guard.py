"""
ONNX Security Scanner.

Detects security risks in ONNX model files (.onnx) without loading tensors
or executing any model code. Uses safe protobuf parsing via the onnx library.

Never executes model code - only safe graph analysis.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Set

import onnx
import structlog

logger = structlog.get_logger()


class ONNXThreatCategory(str, Enum):
    """Categories of threats detected in ONNX files."""
    CUSTOM_OP = "custom_op"           # Untrusted custom op domain
    EXTERNAL_REF = "external_ref"     # External data/URL references
    MALFORMED = "malformed"           # Invalid/corrupted ONNX structure
    SUSPICIOUS_METADATA = "suspicious_metadata"  # Oversized/unusual metadata
    DOS_RISK = "dos_risk"             # Excessively large/complex graph


@dataclass
class ONNXThreat:
    """A single detected threat in an ONNX file."""
    type: str  # ONNXThreatCategory value
    description: str
    confidence: float  # 0.0 - 1.0
    technique_id: str
    node_name: str = ""    # Node name if applicable
    domain: str = ""       # Op domain if applicable
    field: str = ""        # Metadata field if applicable


@dataclass
class ONNXScanResult:
    """Result of scanning an ONNX file."""
    safe: bool
    threats: List[ONNXThreat]
    risk_score: float  # 0.0 - 1.0
    scan_time_ms: float = 0.0
    file_path: str = ""
    node_count: int = 0
    op_domains: Set[str] = field(default_factory=set)
    external_data_count: int = 0


# Trusted op domains (standard ONNX + Microsoft extensions)
TRUSTED_OP_DOMAINS = {
    "",                            # Default ONNX domain
    "ai.onnx",                     # Official ONNX operators
    "ai.onnx.ml",                  # ONNX-ML operators
    "ai.onnx.preview.training",    # ONNX training preview
    "com.microsoft",               # Microsoft ONNX Runtime extensions
    "com.microsoft.nchwc",         # Microsoft NCHWC layout
}

# DoS prevention thresholds
MAX_MODEL_SIZE_MB = 10_000        # 10GB
MAX_NODE_COUNT = 100_000          # Flag very complex graphs
MAX_METADATA_SIZE_KB = 1_024      # 1MB metadata = suspicious
MAX_INITIALIZER_COUNT = 50_000    # Flag excessive initializers

# Patterns for external reference detection
URL_PATTERN = re.compile(r'https?://|ftp://|file://', re.IGNORECASE)
PATH_PATTERN = re.compile(r'[A-Za-z]:\\|\\\\|/etc/|/home/|/tmp/', re.IGNORECASE)


class ONNXGuard:
    """
    ONNX security scanner for custom ops and external references.

    Detects untrusted custom op domains and external data references
    without loading tensor data. Never executes model code.
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        max_file_size_mb: int = MAX_MODEL_SIZE_MB,
    ):
        self.risk_threshold = risk_threshold
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self._stats = {
            "total_scans": 0,
            "threats_detected": 0,
            "files_scanned": 0,
        }

        logger.info(
            "ONNXGuard initialized",
            risk_threshold=risk_threshold,
            max_file_size_mb=max_file_size_mb,
        )

    @property
    def stats(self) -> dict:
        """Get statistics dictionary."""
        return dict(self._stats)

    def _scan_for_external_refs(self, value: str, field_name: str) -> List[ONNXThreat]:
        """Scan a string value for URL and path patterns."""
        threats = []

        if URL_PATTERN.search(value):
            # Truncate long values for display
            display_value = value[:100] + "..." if len(value) > 100 else value
            threats.append(ONNXThreat(
                type=ONNXThreatCategory.EXTERNAL_REF.value,
                description=f"URL detected in {field_name}: {display_value}",
                confidence=0.80,
                technique_id="ONNX-EXT-URL",
                field=field_name,
            ))

        if PATH_PATTERN.search(value):
            display_value = value[:100] + "..." if len(value) > 100 else value
            threats.append(ONNXThreat(
                type=ONNXThreatCategory.EXTERNAL_REF.value,
                description=f"File path detected in {field_name}: {display_value}",
                confidence=0.70,
                technique_id="ONNX-EXT-PATH",
                field=field_name,
            ))

        return threats

    def scan_bytes(self, data: bytes, source_name: str = "<bytes>") -> ONNXScanResult:
        """
        Scan ONNX bytes for security risks.

        Args:
            data: Raw ONNX protobuf bytes
            source_name: Optional name for logging

        Returns:
            ONNXScanResult with safety determination and detected threats
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        threats: List[ONNXThreat] = []
        node_count = 0
        op_domains: Set[str] = set()
        external_data_count = 0

        # Size check
        if len(data) > self.max_file_size_bytes:
            threats.append(ONNXThreat(
                type=ONNXThreatCategory.DOS_RISK.value,
                description=f"File exceeds size limit: {len(data) / (1024*1024):.1f}MB > {self.max_file_size_bytes / (1024*1024)}MB",
                confidence=0.5,
                technique_id="ONNX-DOS-SIZE",
            ))

        # Parse ONNX protobuf
        try:
            model = onnx.load_model_from_string(data)
        except Exception as e:
            threats.append(ONNXThreat(
                type=ONNXThreatCategory.MALFORMED.value,
                description=f"Failed to parse ONNX protobuf: {str(e)}",
                confidence=0.85,
                technique_id="ONNX-MAL-PROTO",
            ))
            risk_score = self._calculate_risk_score(threats)
            elapsed_ms = (time.monotonic() - start) * 1000
            return ONNXScanResult(
                safe=False,
                threats=threats,
                risk_score=risk_score,
                scan_time_ms=round(elapsed_ms, 2),
                file_path=source_name,
                node_count=0,
                op_domains=set(),
                external_data_count=0,
            )

        # Validate graph structure
        try:
            onnx.checker.check_model(model)
        except Exception as e:
            threats.append(ONNXThreat(
                type=ONNXThreatCategory.MALFORMED.value,
                description=f"Invalid ONNX graph structure: {str(e)}",
                confidence=0.80,
                technique_id="ONNX-MAL-GRAPH",
            ))

        # Scan metadata properties for external references
        for prop in model.metadata_props:
            ext_threats = self._scan_for_external_refs(prop.value, f"metadata:{prop.key}")
            threats.extend(ext_threats)

            # Check for oversized metadata
            if len(prop.value) > MAX_METADATA_SIZE_KB * 1024:
                threats.append(ONNXThreat(
                    type=ONNXThreatCategory.SUSPICIOUS_METADATA.value,
                    description=f"Oversized metadata field: {prop.key} ({len(prop.value) / 1024:.1f}KB > {MAX_METADATA_SIZE_KB}KB)",
                    confidence=0.65,
                    technique_id="ONNX-META-LARGE",
                    field=prop.key,
                ))

        # Scan doc_string
        if model.doc_string:
            threats.extend(self._scan_for_external_refs(model.doc_string, "doc_string"))
            if len(model.doc_string) > MAX_METADATA_SIZE_KB * 1024:
                threats.append(ONNXThreat(
                    type=ONNXThreatCategory.SUSPICIOUS_METADATA.value,
                    description=f"Oversized doc_string: {len(model.doc_string) / 1024:.1f}KB",
                    confidence=0.65,
                    technique_id="ONNX-META-LARGE",
                    field="doc_string",
                ))

        # Extract graph info
        if model.graph:
            # Scan graph doc_string
            if model.graph.doc_string:
                threats.extend(self._scan_for_external_refs(model.graph.doc_string, "graph.doc_string"))

            node_count = len(model.graph.node)

            # Collect op domains from all nodes and check for untrusted domains
            for node in model.graph.node:
                domain = node.domain if node.domain else ""
                op_domains.add(domain)

                # Check for untrusted custom op domains
                if domain and domain not in TRUSTED_OP_DOMAINS:
                    threats.append(ONNXThreat(
                        type=ONNXThreatCategory.CUSTOM_OP.value,
                        description=f"Custom op from untrusted domain: {domain}/{node.op_type}",
                        confidence=0.60,
                        technique_id="ONNX-OP-UNTRUSTED",
                        node_name=node.name or node.op_type,
                        domain=domain,
                    ))

            # Scan initializers for external data references
            for initializer in model.graph.initializer:
                # Scan initializer names for embedded paths
                if initializer.name:
                    threats.extend(self._scan_for_external_refs(initializer.name, f"initializer:{initializer.name}"))

                # Check for ONNX external data location
                if initializer.HasField('data_location') and initializer.data_location == onnx.TensorProto.EXTERNAL:
                    external_data_count += 1
                    threats.append(ONNXThreat(
                        type=ONNXThreatCategory.EXTERNAL_REF.value,
                        description=f"External data reference in initializer: {initializer.name}",
                        confidence=0.40,
                        technique_id="ONNX-EXT-DATA",
                        field=initializer.name,
                    ))

        # DoS checks
        if node_count > MAX_NODE_COUNT:
            threats.append(ONNXThreat(
                type=ONNXThreatCategory.DOS_RISK.value,
                description=f"Excessive node count: {node_count} > {MAX_NODE_COUNT}",
                confidence=0.60,
                technique_id="ONNX-DOS-NODES",
            ))

        # Calculate risk score
        risk_score = self._calculate_risk_score(threats)
        safe = risk_score < self.risk_threshold and len(threats) == 0
        elapsed_ms = (time.monotonic() - start) * 1000

        if threats:
            self._stats["threats_detected"] += len(threats)

        logger.info(
            "ONNX scan complete",
            safe=safe,
            threat_count=len(threats),
            risk_score=round(risk_score, 4),
            node_count=node_count,
            op_domains=list(op_domains),
            external_data_count=external_data_count,
            file_path=source_name,
        )

        return ONNXScanResult(
            safe=safe,
            threats=threats,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            file_path=source_name,
            node_count=node_count,
            op_domains=op_domains,
            external_data_count=external_data_count,
        )

    def scan_file(self, file_path: str) -> ONNXScanResult:
        """
        Scan an ONNX file from disk.

        Args:
            file_path: Path to ONNX file

        Returns:
            ONNXScanResult with safety determination and detected threats
        """
        self._stats["files_scanned"] += 1
        path = Path(file_path)

        if not path.exists():
            return ONNXScanResult(
                safe=False,
                threats=[ONNXThreat(
                    type=ONNXThreatCategory.MALFORMED.value,
                    description=f"File not found: {file_path}",
                    confidence=1.0,
                    technique_id="ONNX-ERR-NOTFOUND",
                )],
                risk_score=1.0,
                file_path=file_path,
            )

        # Check file size before reading
        file_size = path.stat().st_size
        if file_size > self.max_file_size_bytes:
            return ONNXScanResult(
                safe=False,
                threats=[ONNXThreat(
                    type=ONNXThreatCategory.DOS_RISK.value,
                    description=f"File exceeds size limit: {file_size / (1024*1024):.1f}MB",
                    confidence=0.5,
                    technique_id="ONNX-DOS-SIZE",
                )],
                risk_score=0.5,
                file_path=file_path,
            )

        try:
            with open(file_path, 'rb') as f:
                data = f.read()
        except Exception as e:
            return ONNXScanResult(
                safe=False,
                threats=[ONNXThreat(
                    type=ONNXThreatCategory.MALFORMED.value,
                    description=f"Failed to read file: {str(e)}",
                    confidence=0.8,
                    technique_id="ONNX-ERR-READ",
                )],
                risk_score=0.8,
                file_path=file_path,
            )

        result = self.scan_bytes(data, file_path)
        result.file_path = file_path
        return result

    def _calculate_risk_score(self, threats: List[ONNXThreat]) -> float:
        """Calculate aggregate risk score from threats using complement-product formula."""
        if not threats:
            return 0.0
        safe_prob = 1.0
        for t in threats:
            safe_prob *= (1.0 - t.confidence)
        return min(round(1.0 - safe_prob, 4), 1.0)


# Singleton pattern
_onnx_guard: Optional[ONNXGuard] = None


def get_onnx_guard() -> ONNXGuard:
    """Get or create the ONNXGuard singleton."""
    global _onnx_guard
    if _onnx_guard is None:
        _onnx_guard = ONNXGuard()
    return _onnx_guard
