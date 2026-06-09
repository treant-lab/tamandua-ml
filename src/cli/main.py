"""Tamandua AI Model Security Scanner CLI."""
import logging
import sys
from pathlib import Path
from typing import Tuple

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import structlog

from src.cli.scanner import ModelScanner
from src.cli.formatters import JsonFormatter, TextFormatter, SarifFormatter

# Configure structlog to output to stderr to avoid mixing with JSON output
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.dev.ConsoleRenderer()
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

# Set logging to stderr at WARNING level
logging.basicConfig(
    format="%(message)s",
    stream=sys.stderr,
    level=logging.WARNING,
)

logger = structlog.get_logger()
console = Console()

FORMATTERS = {
    'json': JsonFormatter(),
    'text': TextFormatter(),
    'sarif': SarifFormatter(),
}


@click.command()
@click.argument('paths', nargs=-1, type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--format', '-f', 'output_format', type=click.Choice(['json', 'text', 'sarif']), default='json',
              help='Output format (default: json)')
@click.option('--output', '-o', type=click.Path(path_type=Path),
              help='Output file (default: stdout)')
@click.option('--recursive/--no-recursive', '-r', default=True,
              help='Recursively scan directories (default: True)')
@click.option('--parallel', '-j', type=int, default=None,
              help='Number of parallel workers (default: CPU count)')
@click.option('--severity', '-s', type=click.Choice(['low', 'medium', 'high', 'critical']),
              default='low', help='Minimum severity threshold (default: low)')
@click.option('--quiet', '-q', is_flag=True, help='Suppress progress output')
@click.option('--watch', '-w', is_flag=True, help='Watch mode: continuously scan for new/modified files')
@click.version_option(version='4.0.0', prog_name='tamandua-scan')
def scan(paths: Tuple[Path, ...], output_format: str, output: Path, recursive: bool,
         parallel: int, severity: str, quiet: bool, watch: bool) -> None:
    """Scan AI model files for security threats.

    Supports pickle (.pkl, .pt, .pth), GGUF (.gguf), safetensors (.safetensors),
    and ONNX (.onnx) formats.

    Examples:

        tamandua-scan model.pkl

        tamandua-scan ./models/ --format text

        tamandua-scan . --output results.sarif --format sarif

        tamandua-scan ./models/ --watch --format text
    """
    try:
        scanner = ModelScanner(severity_threshold=severity)
        formatter = FORMATTERS[output_format]

        # Watch mode
        if watch:
            from src.cli.watch import watch_mode
            watch_mode(list(paths), scanner, formatter, recursive=recursive)
            sys.exit(0)  # Normal exit after watch mode ends

        # Scan with progress bar (unless quiet or output to stdout)
        # Progress goes to stderr so it doesn't interfere with JSON output
        if not quiet and output:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=Console(stderr=True),
            ) as progress:
                progress.add_task("Scanning files...", total=None)
                results = scanner.scan_paths(list(paths), recursive=recursive, max_workers=parallel)
        else:
            results = scanner.scan_paths(list(paths), recursive=recursive, max_workers=parallel)

        # Format output
        output_text = formatter.format(results)

        # Write to file or stdout
        if output:
            output.write_text(output_text)
            if not quiet:
                console.print(f"[green]Results written to {output}[/green]")
        else:
            print(output_text)

        # Determine exit code (CLI-04)
        threat_count = sum(len(r.threats) for r in results)
        error_count = sum(1 for r in results if r.error)

        if error_count > 0:
            sys.exit(2)
        elif threat_count > 0:
            sys.exit(1)
        else:
            sys.exit(0)

    except Exception as e:
        logger.error("scan_failed", error=str(e))
        console.print(f"[red]Error: {e}[/red]", err=True)
        sys.exit(2)


def main():
    """Entry point for console script."""
    scan()


if __name__ == '__main__':
    main()
