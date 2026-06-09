"""
Tests for watch mode with watchdog.
"""

import time
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.cli.watch import ModelFileHandler, watch_mode
from src.cli.scanner import ModelScanner, ScanResult
from src.cli.formatters.json import JsonFormatter


@pytest.mark.integration
class TestWatchMode:
    """Test suite for watch mode file monitoring."""

    @pytest.fixture
    def scanner(self):
        """Create mock scanner."""
        scanner = MagicMock(spec=ModelScanner)
        scanner.scan_file = MagicMock(return_value=ScanResult(
            file_path=Path("test.pkl"),
            format="pickle",
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=5.0,
        ))
        return scanner

    @pytest.fixture
    def formatter(self):
        """Create formatter instance."""
        return JsonFormatter()

    @pytest.fixture
    def temp_dir(self, tmp_path):
        """Create temp directory for file operations."""
        return tmp_path

    def test_handler_filters_supported_extensions(self, scanner, formatter):
        """Test 1: Handler identifies supported file extensions."""
        handler = ModelFileHandler(scanner, formatter)

        # Supported extensions
        assert handler._is_supported(Path("model.pkl"))
        assert handler._is_supported(Path("model.pt"))
        assert handler._is_supported(Path("model.gguf"))
        assert handler._is_supported(Path("model.safetensors"))
        assert handler._is_supported(Path("model.onnx"))

        # Unsupported extensions
        assert not handler._is_supported(Path("README.md"))
        assert not handler._is_supported(Path("data.json"))
        assert not handler._is_supported(Path("script.py"))

    def test_on_created_triggers_scan(self, scanner, formatter, temp_dir):
        """Test 2: on_created event triggers scan for supported file extensions."""
        handler = ModelFileHandler(scanner, formatter)

        # Create a file event
        test_file = temp_dir / "test.pkl"
        test_file.write_text("test")

        from watchdog.events import FileCreatedEvent
        event = FileCreatedEvent(str(test_file))

        # Trigger on_created
        handler.on_created(event)

        # Verify scanner was called
        scanner.scan_file.assert_called_once()
        called_path = scanner.scan_file.call_args[0][0]
        assert called_path.name == "test.pkl"

    def test_on_modified_triggers_scan(self, scanner, formatter, temp_dir):
        """Test 3: on_modified event triggers scan for supported file extensions."""
        handler = ModelFileHandler(scanner, formatter)

        # Create a file event
        test_file = temp_dir / "test.pkl"
        test_file.write_text("test")

        from watchdog.events import FileModifiedEvent
        event = FileModifiedEvent(str(test_file))

        # Trigger on_modified
        handler.on_modified(event)

        # Verify scanner was called
        scanner.scan_file.assert_called_once()
        called_path = scanner.scan_file.call_args[0][0]
        assert called_path.name == "test.pkl"

    def test_unsupported_extensions_ignored(self, scanner, formatter, temp_dir):
        """Test 4: Unsupported file extensions are ignored (no scan)."""
        handler = ModelFileHandler(scanner, formatter)

        # Create unsupported file event
        test_file = temp_dir / "README.md"
        test_file.write_text("test")

        from watchdog.events import FileCreatedEvent
        event = FileCreatedEvent(str(test_file))

        # Trigger on_created
        handler.on_created(event)

        # Verify scanner was NOT called
        scanner.scan_file.assert_not_called()

    def test_directory_events_ignored(self, scanner, formatter, temp_dir):
        """Test: Directory creation/modification events are ignored."""
        handler = ModelFileHandler(scanner, formatter)

        # Create directory event
        test_dir = temp_dir / "models"
        test_dir.mkdir()

        from watchdog.events import DirCreatedEvent
        event = DirCreatedEvent(str(test_dir))
        event.is_directory = True

        # Trigger on_created
        handler.on_created(event)

        # Verify scanner was NOT called
        scanner.scan_file.assert_not_called()

    @pytest.mark.timeout(5)
    def test_watch_mode_starts_observer(self, scanner, formatter, temp_dir):
        """Test 5: watch_mode() starts Observer on given paths."""
        # Use patch to avoid actually starting the observer loop
        with patch('src.cli.watch.Observer') as MockObserver:
            mock_observer = MagicMock()
            MockObserver.return_value = mock_observer

            # Mock sleep to exit after 1 iteration
            with patch('src.cli.watch.time.sleep', side_effect=KeyboardInterrupt):
                try:
                    watch_mode([temp_dir], scanner, formatter, recursive=True)
                except KeyboardInterrupt:
                    pass

            # Verify observer was started and stopped
            mock_observer.schedule.assert_called_once()
            mock_observer.start.assert_called_once()
            mock_observer.stop.assert_called_once()
            mock_observer.join.assert_called_once()

    @pytest.mark.timeout(5)
    def test_watch_mode_keyboard_interrupt(self, scanner, formatter, temp_dir):
        """Test 6: Watch mode can be stopped with KeyboardInterrupt."""
        with patch('src.cli.watch.Observer') as MockObserver:
            mock_observer = MagicMock()
            MockObserver.return_value = mock_observer

            # Simulate KeyboardInterrupt after start
            with patch('src.cli.watch.time.sleep', side_effect=KeyboardInterrupt):
                try:
                    watch_mode([temp_dir], scanner, formatter)
                except KeyboardInterrupt:
                    pass  # Expected

            # Observer should be stopped gracefully
            mock_observer.stop.assert_called_once()
            mock_observer.join.assert_called_once()

    def test_scan_error_handling(self, scanner, formatter, temp_dir):
        """Test: Handler gracefully handles scan errors."""
        # Configure scanner to raise exception
        scanner.scan_file = MagicMock(side_effect=Exception("Scan failed"))

        handler = ModelFileHandler(scanner, formatter)

        test_file = temp_dir / "test.pkl"
        test_file.write_text("test")

        from watchdog.events import FileCreatedEvent
        event = FileCreatedEvent(str(test_file))

        # Should not raise exception
        handler.on_created(event)

        # Verify scanner was called
        scanner.scan_file.assert_called_once()
