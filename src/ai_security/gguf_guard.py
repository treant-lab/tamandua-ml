"""
GGUF Security Scanner.

Detects CVE-2024-34359 template injection exploits in GGUF files (.gguf) without
loading tensor data. Uses Jinja2 AST analysis to detect sandbox escapes.

Never loads tensors or executes templates - only safe metadata analysis.
"""

from __future__ import annotations

import io
import os
import re
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

import structlog
from gguf import GGUFReader
from jinja2 import Environment, TemplateSyntaxError
from jinja2.nodes import Getattr, Call, Name

logger = structlog.get_logger()


class GGUFThreatCategory(str, Enum):
    """Categories of threats detected in GGUF files."""
    TEMPLATE_INJECTION = "template_injection"
    SUSPICIOUS_METADATA = "suspicious_metadata"
    MALFORMED = "malformed"


@dataclass
class GGUFThreat:
    """A single detected threat in a GGUF file."""
    type: str  # GGUFThreatCategory value
    description: str
    confidence: float  # 0.0 - 1.0
    technique_id: str
    field: str = ""  # Metadata field name
    pattern: str = ""  # Matched pattern


@dataclass
class GGUFScanResult:
    """Result of scanning a GGUF file."""
    safe: bool
    threats: List[GGUFThreat]
    risk_score: float  # 0.0 - 1.0
    scan_time_ms: float = 0.0
    file_path: str = ""
    metadata_fields_scanned: int = 0


# Known dangerous objects from CVE-2024-34359 research
DANGEROUS_OBJECTS = {
    "lipsum",           # {{ lipsum.__globals__["os"].popen("cmd").read() }}
    "cycler",           # {{ cycler.__init__.__globals__ }}
    "joiner",           # Similar to cycler
    "namespace",        # Jinja2 namespace object
    "config",           # Application config object
    "self",             # {{ self._TemplateReference__context }}
}

DANGEROUS_ATTRIBUTES = {
    "__globals__",      # Access to global scope
    "__builtins__",     # Access to built-in functions
    "__import__",       # Dynamic import
    "__class__",        # Class introspection
    "__mro__",          # Method resolution order
    "__subclasses__",   # Get all subclasses
    "__init__",         # Constructor (often has __globals__)
    "__getattribute__", # Attribute access override
    "_TemplateReference__context",  # Jinja2 internal context
}

DANGEROUS_FUNCTIONS = {
    "eval", "exec", "compile", "__import__",
    "open", "file", "popen",
    "input", "raw_input",
}

# Metadata field size limits (DoS prevention)
MAX_TEMPLATE_SIZE = 50_000  # 50KB
MAX_METADATA_SIZE = 10_000   # 10KB


def _analyze_jinja2_template_ast(template_str: str) -> List[GGUFThreat]:
    """
    Analyze Jinja2 template AST for CVE-2024-34359 patterns.

    Returns list of detected threats.
    """
    threats = []
    env = Environment()

    # Parse template into AST
    try:
        ast = env.parse(template_str)
    except TemplateSyntaxError as e:
        threats.append(GGUFThreat(
            type=GGUFThreatCategory.MALFORMED.value,
            description=f"Invalid Jinja2 syntax: {str(e)}",
            confidence=0.7,
            technique_id="GGUF-MAL-SYNTAX",
        ))
        return threats
    except Exception as e:
        threats.append(GGUFThreat(
            type=GGUFThreatCategory.MALFORMED.value,
            description=f"Template parsing failed: {str(e)}",
            confidence=0.8,
            technique_id="GGUF-MAL-PARSE",
        ))
        return threats

    # Traverse AST for dangerous patterns
    for node in ast.find_all((Getattr, Call, Name)):
        if isinstance(node, Getattr):
            attr_name = node.attr

            # Direct dangerous attribute access
            if attr_name in DANGEROUS_ATTRIBUTES:
                threats.append(GGUFThreat(
                    type=GGUFThreatCategory.TEMPLATE_INJECTION.value,
                    description=f"Dangerous attribute access: {attr_name}",
                    confidence=0.95,
                    technique_id="GGUF-CVE-34359",
                    pattern=attr_name,
                ))

            # Check if accessing attribute on dangerous object
            if isinstance(node.node, Name) and node.node.name in DANGEROUS_OBJECTS:
                threats.append(GGUFThreat(
                    type=GGUFThreatCategory.TEMPLATE_INJECTION.value,
                    description=f"Suspicious object access: {node.node.name}.{attr_name}",
                    confidence=0.85,
                    technique_id="GGUF-CVE-34359",
                    pattern=f"{node.node.name}.{attr_name}",
                ))

        elif isinstance(node, Call):
            if isinstance(node.node, Name):
                func_name = node.node.name
                if func_name in DANGEROUS_FUNCTIONS:
                    threats.append(GGUFThreat(
                        type=GGUFThreatCategory.TEMPLATE_INJECTION.value,
                        description=f"Dangerous function call: {func_name}()",
                        confidence=0.95,
                        technique_id="GGUF-CVE-34359",
                        pattern=func_name,
                    ))

        elif isinstance(node, Name):
            if node.name in DANGEROUS_OBJECTS:
                threats.append(GGUFThreat(
                    type=GGUFThreatCategory.TEMPLATE_INJECTION.value,
                    description=f"Reference to dangerous object: {node.name}",
                    confidence=0.75,
                    technique_id="GGUF-CVE-34359",
                    pattern=node.name,
                ))

    return threats


def _extract_gguf_metadata(file_path: str) -> dict:
    """
    Extract all metadata from GGUF file without loading tensors.

    Returns dict of metadata key-value pairs with proper type decoding.
    """
    try:
        reader = GGUFReader(file_path)
    except Exception as e:
        logger.error("Failed to open GGUF file", error=str(e), path=file_path)
        raise

    metadata = {}
    for key, field in reader.fields.items():
        if field.data:
            raw_value = field.parts[field.data[0]]
            # Decode string types (GGUFValueType.STRING = 8)
            if field.types and field.types[0].value == 8:
                # String values are stored as memmap of bytes - decode to UTF-8
                if hasattr(raw_value, 'tobytes'):
                    metadata[key] = raw_value.tobytes().decode('utf-8', errors='replace')
                else:
                    metadata[key] = str(raw_value)
            else:
                # Numeric types: extract scalar value if possible
                if hasattr(raw_value, '__len__') and len(raw_value) == 1:
                    metadata[key] = raw_value[0]
                else:
                    metadata[key] = raw_value
        else:
            metadata[key] = None

    logger.info("Extracted GGUF metadata", field_count=len(metadata), file_path=file_path)
    return metadata


class GGUFGuard:
    """
    GGUF security scanner for CVE-2024-34359 template injection.

    Detects malicious Jinja2 templates in GGUF metadata without loading
    tensor data. Never executes template code - only safe AST analysis.
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        max_file_size_mb: int = 5000,  # 7B models ~4GB
    ):
        self.risk_threshold = risk_threshold
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self._stats = {
            "total_scans": 0,
            "threats_detected": 0,
            "files_scanned": 0,
        }

        logger.info(
            "GGUFGuard initialized",
            risk_threshold=risk_threshold,
            max_file_size_mb=max_file_size_mb,
        )

    @property
    def stats(self) -> dict:
        """Get statistics dictionary."""
        return dict(self._stats)

    def scan_bytes(self, data: bytes, source_name: str = "<bytes>") -> GGUFScanResult:
        """
        Scan GGUF bytes for template injection and malicious metadata.

        NOT IMPLEMENTED: GGUF files require file path for GGUFReader.
        Always use scan_file() instead.
        """
        raise NotImplementedError(
            "GGUF scanning requires file path. Use scan_file() instead."
        )

    def scan_file(self, file_path: str) -> GGUFScanResult:
        """
        Scan a GGUF file for template injection and malicious metadata.

        Args:
            file_path: Path to GGUF file

        Returns:
            GGUFScanResult with safety determination and detected threats
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        self._stats["files_scanned"] += 1
        threats: List[GGUFThreat] = []
        path = Path(file_path)

        if not path.exists():
            return GGUFScanResult(
                safe=False,
                threats=[GGUFThreat(
                    type=GGUFThreatCategory.MALFORMED.value,
                    description=f"File not found: {file_path}",
                    confidence=1.0,
                    technique_id="GGUF-ERR-NOTFOUND",
                )],
                risk_score=1.0,
                file_path=file_path,
            )

        # Check file size
        file_size = path.stat().st_size
        if file_size > self.max_file_size_bytes:
            return GGUFScanResult(
                safe=False,
                threats=[GGUFThreat(
                    type=GGUFThreatCategory.MALFORMED.value,
                    description=f"File exceeds size limit: {file_size / (1024*1024):.1f}MB",
                    confidence=0.5,
                    technique_id="GGUF-ERR-TOOLARGE",
                )],
                risk_score=0.5,
                file_path=file_path,
            )

        # Extract metadata
        try:
            metadata = _extract_gguf_metadata(file_path)
        except Exception as e:
            threats.append(GGUFThreat(
                type=GGUFThreatCategory.MALFORMED.value,
                description=f"Failed to extract metadata: {str(e)}",
                confidence=0.8,
                technique_id="GGUF-ERR-META",
            ))
            risk_score = 0.8
            elapsed_ms = (time.monotonic() - start) * 1000
            return GGUFScanResult(
                safe=False,
                threats=threats,
                risk_score=risk_score,
                scan_time_ms=round(elapsed_ms, 2),
                file_path=file_path,
            )

        # Primary target: tokenizer.chat_template
        chat_template = metadata.get("tokenizer.chat_template", "")
        if chat_template:
            if len(chat_template) > MAX_TEMPLATE_SIZE:
                threats.append(GGUFThreat(
                    type=GGUFThreatCategory.SUSPICIOUS_METADATA.value,
                    description=f"Excessively large chat_template: {len(chat_template)} bytes",
                    confidence=0.8,
                    technique_id="GGUF-META-LARGE",
                    field="tokenizer.chat_template",
                ))
                # Analyze first 50KB only
                chat_template = chat_template[:MAX_TEMPLATE_SIZE]

            # Analyze template for injection
            template_threats = _analyze_jinja2_template_ast(chat_template)
            for threat in template_threats:
                threat.field = "tokenizer.chat_template"
            threats.extend(template_threats)

        # Secondary fields to check
        for field_name in ["general.description", "general.author", "general.license"]:
            field_value = metadata.get(field_name, "")
            if isinstance(field_value, str) and len(field_value) > MAX_METADATA_SIZE:
                threats.append(GGUFThreat(
                    type=GGUFThreatCategory.SUSPICIOUS_METADATA.value,
                    description=f"Unusually large {field_name}: {len(field_value)} bytes",
                    confidence=0.6,
                    technique_id="GGUF-META-LARGE",
                    field=field_name,
                ))

        # Calculate risk score (same as PickleGuard)
        risk_score = self._calculate_risk_score(threats)
        safe = risk_score < self.risk_threshold and len(threats) == 0
        elapsed_ms = (time.monotonic() - start) * 1000

        if threats:
            self._stats["threats_detected"] += len(threats)

        logger.info(
            "GGUF scan complete",
            safe=safe,
            threat_count=len(threats),
            risk_score=round(risk_score, 4),
            file_path=file_path,
        )

        return GGUFScanResult(
            safe=safe,
            threats=threats,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            file_path=file_path,
            metadata_fields_scanned=len(metadata),
        )

    def _calculate_risk_score(self, threats: List[GGUFThreat]) -> float:
        """Calculate aggregate risk score from threats."""
        if not threats:
            return 0.0
        safe_prob = 1.0
        for t in threats:
            safe_prob *= (1.0 - t.confidence)
        return min(round(1.0 - safe_prob, 4), 1.0)


# Singleton pattern
_gguf_guard: Optional[GGUFGuard] = None


def get_gguf_guard() -> GGUFGuard:
    """Get or create the GGUFGuard singleton."""
    global _gguf_guard
    if _gguf_guard is None:
        _gguf_guard = GGUFGuard()
    return _gguf_guard
