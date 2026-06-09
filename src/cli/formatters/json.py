"""
JSON Output Formatter.

Formats scan results as JSON with results array and summary statistics.
"""

import json
from typing import List

from src.cli.scanner import ScanResult


class JsonFormatter:
    """
    JSON output formatter for scan results.

    Produces structured JSON with:
    - version: Format version
    - tool: Tool name
    - results: Array of scan result objects
    - summary: Aggregate statistics
    """

    def format(self, results: List[ScanResult]) -> str:
        """
        Format scan results as JSON.

        Args:
            results: List of ScanResult objects

        Returns:
            JSON string with results and summary
        """
        output = {
            'version': '1.0',
            'tool': 'tamandua-scan',
            'results': [self._result_to_dict(r) for r in results],
            'summary': self._build_summary(results),
        }

        return json.dumps(output, indent=2)

    def _result_to_dict(self, result: ScanResult) -> dict:
        """Convert ScanResult to dictionary."""
        return {
            'file_path': str(result.file_path),
            'format': result.format,
            'safe': result.safe,
            'threats': result.threats,
            'risk_score': result.risk_score,
            'scan_time_ms': result.scan_time_ms,
            'error': result.error,
        }

    def _build_summary(self, results: List[ScanResult]) -> dict:
        """
        Build summary statistics.

        Args:
            results: List of ScanResult objects

        Returns:
            Summary dictionary with counts and totals
        """
        total_files = len(results)
        threats_found = sum(len(r.threats) for r in results)
        clean_files = sum(1 for r in results if r.safe)
        total_scan_time_ms = sum(r.scan_time_ms for r in results)

        return {
            'total_files': total_files,
            'threats_found': threats_found,
            'clean_files': clean_files,
            'total_scan_time_ms': round(total_scan_time_ms, 2),
        }
