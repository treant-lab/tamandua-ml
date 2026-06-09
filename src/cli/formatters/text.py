"""
Text Output Formatter.

Formats scan results as human-readable Rich table.
"""

from typing import List

from rich.console import Console
from rich.table import Table

from src.cli.scanner import ScanResult


class TextFormatter:
    """
    Text output formatter for scan results.

    Produces Rich-formatted table with:
    - File path
    - Format
    - Status (CLEAN/THREAT with color)
    - Threat count
    - Risk score
    - Scan time
    """

    def format(self, results: List[ScanResult]) -> str:
        """
        Format scan results as Rich table.

        Args:
            results: List of ScanResult objects

        Returns:
            Text string with Rich table
        """
        # Create table
        table = Table(title="Tamandua AI Model Scan Results")

        # Add columns
        table.add_column("File", style="cyan", no_wrap=False)
        table.add_column("Format", style="magenta")
        table.add_column("Status", justify="center")
        table.add_column("Threats", justify="right")
        table.add_column("Risk Score", justify="right")
        table.add_column("Time (ms)", justify="right")

        # Add rows
        for result in results:
            # Determine status with color
            if result.error:
                status = "[yellow]ERROR[/yellow]"
            elif result.safe:
                status = "[green]CLEAN[/green]"
            else:
                status = "[red]THREAT[/red]"

            table.add_row(
                str(result.file_path.name),  # Just filename, not full path
                result.format,
                status,
                str(len(result.threats)),
                f"{result.risk_score:.2f}",
                f"{result.scan_time_ms:.1f}",
            )

        # Render to string
        console = Console(force_terminal=True, record=True)
        console.print(table)
        return console.export_text()
