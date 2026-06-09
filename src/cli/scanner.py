"""
Model Scanner Orchestration.

Orchestrates AI model security scanning across multiple formats (pickle, GGUF,
safetensors, ONNX) by delegating to format-specific guards.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import structlog

from src.ai_security import (
    get_pickle_guard,
    get_gguf_guard,
    get_safetensors_guard,
    get_onnx_guard,
)

logger = structlog.get_logger()


# File extension to format mapping
EXTENSIONS = {
    '.pkl': 'pickle',
    '.pickle': 'pickle',
    '.pt': 'pickle',
    '.pth': 'pickle',
    '.gguf': 'gguf',
    '.safetensors': 'safetensors',
    '.onnx': 'onnx',
}


@dataclass
class ScanResult:
    """Result of scanning a single model file."""
    file_path: Path
    format: str
    safe: bool
    threats: List[dict]  # Normalized threat dicts
    risk_score: float
    scan_time_ms: float
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'file_path': str(self.file_path),
            'format': self.format,
            'safe': self.safe,
            'threats': self.threats,
            'risk_score': self.risk_score,
            'scan_time_ms': self.scan_time_ms,
            'error': self.error,
        }


class ModelScanner:
    """
    AI Model Security Scanner.

    Orchestrates scanning across multiple model formats by delegating to
    format-specific guards (pickle, GGUF, safetensors, ONNX).

    Supports:
    - Automatic format detection by file extension
    - Parallel scanning with ThreadPoolExecutor (CLI-07)
    - Severity threshold filtering (CLI-08)
    - Recursive directory scanning
    """

    # Severity levels for threat filtering
    SEVERITY_LEVELS = {
        'low': 0,
        'medium': 1,
        'high': 2,
        'critical': 3,
    }

    def __init__(self, severity_threshold: str = 'low'):
        """
        Initialize ModelScanner.

        Args:
            severity_threshold: Minimum severity to report ('low', 'medium', 'high', 'critical')
        """
        self.severity_threshold = severity_threshold
        self.threshold_level = self.SEVERITY_LEVELS.get(severity_threshold, 0)

        # Lazy-init guards (singletons)
        self._guards = {}

        logger.info(
            "ModelScanner initialized",
            severity_threshold=severity_threshold,
        )

    def _get_guard(self, format_name: str):
        """Get or create guard for the given format."""
        if format_name not in self._guards:
            if format_name == 'pickle':
                self._guards['pickle'] = get_pickle_guard()
            elif format_name == 'gguf':
                self._guards['gguf'] = get_gguf_guard()
            elif format_name == 'safetensors':
                self._guards['safetensors'] = get_safetensors_guard()
            elif format_name == 'onnx':
                self._guards['onnx'] = get_onnx_guard()
        return self._guards.get(format_name)

    def _infer_severity(self, confidence: float) -> str:
        """
        Infer severity level from threat confidence score.

        Args:
            confidence: Confidence score (0.0 - 1.0)

        Returns:
            Severity level: 'critical', 'high', 'medium', or 'low'
        """
        if confidence >= 0.9:
            return 'critical'
        elif confidence >= 0.7:
            return 'high'
        elif confidence >= 0.5:
            return 'medium'
        else:
            return 'low'

    def _normalize_threat(self, threat) -> dict:
        """
        Normalize guard-specific threat to common dict format.

        Args:
            threat: Guard-specific threat object (PickleThreat, ONNXThreat, etc.)

        Returns:
            Normalized threat dictionary
        """
        return {
            'type': threat.type,
            'description': threat.description,
            'confidence': threat.confidence,
            'technique_id': threat.technique_id,
            'severity': self._infer_severity(threat.confidence),
        }

    def _filter_by_severity(self, threats: List[dict]) -> List[dict]:
        """
        Filter threats by severity threshold (CLI-08).

        Args:
            threats: List of normalized threat dicts

        Returns:
            Filtered list of threats meeting threshold
        """
        return [
            t for t in threats
            if self.SEVERITY_LEVELS.get(t['severity'], 0) >= self.threshold_level
        ]

    def scan_file(self, path: Path) -> ScanResult:
        """
        Scan a single model file.

        Args:
            path: Path to model file

        Returns:
            ScanResult with threat information
        """
        # Detect format by extension
        extension = path.suffix.lower()
        format_name = EXTENSIONS.get(extension)

        if not format_name:
            return ScanResult(
                file_path=path,
                format='unknown',
                safe=False,
                threats=[],
                risk_score=0.0,
                scan_time_ms=0.0,
                error=f"Unsupported format: {extension}",
            )

        # Get appropriate guard
        guard = self._get_guard(format_name)
        if not guard:
            return ScanResult(
                file_path=path,
                format=format_name,
                safe=False,
                threats=[],
                risk_score=0.0,
                scan_time_ms=0.0,
                error=f"Guard not available for format: {format_name}",
            )

        # Scan with guard
        try:
            result = guard.scan_file(str(path))

            # Normalize threats
            normalized_threats = [
                self._normalize_threat(t) for t in result.threats
            ]

            # Filter by severity threshold (CLI-08)
            filtered_threats = self._filter_by_severity(normalized_threats)

            # SafetensorsScanResult uses 'valid', others use 'safe'
            is_safe = getattr(result, 'safe', getattr(result, 'valid', False))

            return ScanResult(
                file_path=path,
                format=format_name,
                safe=is_safe and len(filtered_threats) == 0,
                threats=filtered_threats,
                risk_score=result.risk_score,
                scan_time_ms=result.scan_time_ms,
                error=None,
            )

        except Exception as e:
            logger.error("scan_failed", error=str(e), file=str(path))
            return ScanResult(
                file_path=path,
                format=format_name,
                safe=False,
                threats=[],
                risk_score=0.0,
                scan_time_ms=0.0,
                error=f"Scan error: {str(e)}",
            )

    def scan_paths(
        self,
        paths: List[Path],
        recursive: bool = True,
        max_workers: int = None,
    ) -> List[ScanResult]:
        """
        Scan multiple paths (files or directories).

        Args:
            paths: List of file or directory paths
            recursive: Recursively scan directories
            max_workers: Number of parallel workers (default: CPU count) (CLI-07)

        Returns:
            List of ScanResult objects
        """
        # Collect all files to scan
        files_to_scan = []

        for path in paths:
            if path.is_file():
                files_to_scan.append(path)
            elif path.is_dir():
                # Find all model files in directory
                if recursive:
                    for ext in EXTENSIONS.keys():
                        files_to_scan.extend(path.rglob(f'*{ext}'))
                else:
                    for ext in EXTENSIONS.keys():
                        files_to_scan.extend(path.glob(f'*{ext}'))

        # Remove duplicates
        files_to_scan = list(set(files_to_scan))

        logger.info(
            "scan_paths_starting",
            file_count=len(files_to_scan),
            recursive=recursive,
            max_workers=max_workers,
        )

        # Parallel scanning with ThreadPoolExecutor (CLI-07)
        results = []
        workers = max_workers or os.cpu_count()

        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Submit all scan tasks
            future_to_path = {
                executor.submit(self.scan_file, file_path): file_path
                for file_path in files_to_scan
            }

            # Collect results as they complete
            for future in as_completed(future_to_path):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    path = future_to_path[future]
                    logger.error("parallel_scan_failed", error=str(e), file=str(path))
                    results.append(ScanResult(
                        file_path=path,
                        format='unknown',
                        safe=False,
                        threats=[],
                        risk_score=0.0,
                        scan_time_ms=0.0,
                        error=f"Parallel scan error: {str(e)}",
                    ))

        logger.info(
            "scan_paths_complete",
            scanned=len(results),
            threats_found=sum(len(r.threats) for r in results),
        )

        return results
