"""Watch mode for continuous file monitoring."""
import time
from pathlib import Path
from typing import List

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent
from rich.console import Console
import structlog

from src.cli.scanner import ModelScanner, EXTENSIONS

logger = structlog.get_logger()
console = Console()


class ModelFileHandler(FileSystemEventHandler):
    """Handle file system events for model files."""

    def __init__(self, scanner: ModelScanner, formatter):
        self.scanner = scanner
        self.formatter = formatter
        self.supported_extensions = set(EXTENSIONS.keys())

    def _is_supported(self, path: Path) -> bool:
        """Check if file has supported extension."""
        return path.suffix.lower() in self.supported_extensions

    def on_created(self, event):
        """Handle file creation event."""
        if event.is_directory:
            return
        path = Path(event.src_path)
        if self._is_supported(path):
            self._scan_and_report(path)

    def on_modified(self, event):
        """Handle file modification event."""
        if event.is_directory:
            return
        path = Path(event.src_path)
        if self._is_supported(path):
            self._scan_and_report(path)

    def _scan_and_report(self, path: Path):
        """Scan file and print results."""
        logger.info("file_detected", path=str(path))
        console.print(f"\n[cyan]Scanning: {path}[/cyan]")

        try:
            result = self.scanner.scan_file(path)
            output = self.formatter.format([result])
            print(output)

            if result.threats:
                console.print(f"[red]THREAT DETECTED: {len(result.threats)} issue(s)[/red]")
            else:
                console.print(f"[green]CLEAN[/green]")
        except Exception as e:
            logger.error("scan_failed", path=str(path), error=str(e))
            console.print(f"[red]Error scanning {path}: {e}[/red]")


def watch_mode(paths: List[Path], scanner: ModelScanner, formatter, recursive: bool = True) -> None:
    """
    Watch directories for model file changes.

    Args:
        paths: Directories to watch
        scanner: ModelScanner instance
        formatter: Output formatter (JsonFormatter, TextFormatter, SarifFormatter)
        recursive: Watch subdirectories recursively
    """
    event_handler = ModelFileHandler(scanner, formatter)
    observer = Observer()

    # Schedule watchers for all paths
    for path in paths:
        if path.is_dir():
            observer.schedule(event_handler, str(path), recursive=recursive)
            console.print(f"[green]Watching: {path}[/green]")
        elif path.is_file():
            # Watch the parent directory for single file
            observer.schedule(event_handler, str(path.parent), recursive=False)
            console.print(f"[green]Watching: {path.parent} (for {path.name})[/green]")

    console.print("\n[yellow]Press Ctrl+C to stop watching[/yellow]\n")

    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping watch mode...[/yellow]")
        observer.stop()
    observer.join()

    console.print("[green]Watch mode stopped[/green]")
