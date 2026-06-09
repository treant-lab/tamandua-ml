"""
Main profiler implementation for ML service.
"""

import asyncio
import logging
import psutil
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ProfilerConfig:
    """Profiler configuration."""

    cpu_profiling_enabled: bool = False
    memory_profiling_enabled: bool = False
    gpu_profiling_enabled: bool = False
    tensorboard_enabled: bool = False

    # CPU profiling
    cpu_sample_frequency: int = 99  # Hz

    # Memory profiling
    memory_sample_interval: float = 0.1  # seconds

    # Output paths
    output_dir: Path = field(default_factory=lambda: Path("./profiling_output"))

    # Pyroscope integration
    pyroscope_url: Optional[str] = None
    pyroscope_app_name: str = "tamandua-ml"
    pyroscope_tags: Dict[str, str] = field(default_factory=dict)


class Profiler:
    """
    Main profiler for ML service.

    Coordinates CPU, memory, and GPU profiling.
    """

    def __init__(self, config: ProfilerConfig):
        self.config = config
        self.running = False

        # Create output directory
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize profilers
        self.cpu_profiler = None
        self.memory_profiler = None
        self.gpu_profiler = None
        self.tensorboard_profiler = None

        if config.cpu_profiling_enabled:
            from .cpu_profiler import CPUProfiler

            self.cpu_profiler = CPUProfiler(config)

        if config.memory_profiling_enabled:
            from .memory_profiler import MemoryProfiler

            self.memory_profiler = MemoryProfiler(config)

        if config.gpu_profiling_enabled:
            from .gpu import GPUProfiler

            self.gpu_profiler = GPUProfiler(config)

        if config.tensorboard_enabled:
            from .tensorboard import TensorBoardProfiler

            self.tensorboard_profiler = TensorBoardProfiler(config)

        # Pyroscope client
        self.pyroscope_client = None
        if config.pyroscope_url:
            try:
                from .pyroscope_client import PyroscopeClient

                self.pyroscope_client = PyroscopeClient(config)
            except ImportError:
                logger.warning("Pyroscope client not available")

    async def start(self):
        """Start profiling."""
        if self.running:
            logger.warning("Profiler already running")
            return

        logger.info("Starting profiler")
        self.running = True

        # Start individual profilers
        if self.cpu_profiler:
            await self.cpu_profiler.start()

        if self.memory_profiler:
            await self.memory_profiler.start()

        if self.gpu_profiler:
            await self.gpu_profiler.start()

        if self.tensorboard_profiler:
            await self.tensorboard_profiler.start()

        if self.pyroscope_client:
            await self.pyroscope_client.start()

    async def stop(self):
        """Stop profiling."""
        if not self.running:
            logger.warning("Profiler not running")
            return

        logger.info("Stopping profiler")
        self.running = False

        # Stop individual profilers
        if self.pyroscope_client:
            await self.pyroscope_client.stop()

        if self.tensorboard_profiler:
            await self.tensorboard_profiler.stop()

        if self.gpu_profiler:
            await self.gpu_profiler.stop()

        if self.memory_profiler:
            await self.memory_profiler.stop()

        if self.cpu_profiler:
            await self.cpu_profiler.stop()

    def get_stats(self) -> Dict[str, Any]:
        """Get current profiling statistics."""
        stats = {
            "timestamp": time.time(),
            "system": self._get_system_stats(),
        }

        if self.cpu_profiler:
            stats["cpu"] = self.cpu_profiler.get_stats()

        if self.memory_profiler:
            stats["memory"] = self.memory_profiler.get_stats()

        if self.gpu_profiler:
            stats["gpu"] = self.gpu_profiler.get_stats()

        return stats

    def _get_system_stats(self) -> Dict[str, Any]:
        """Get system-level statistics."""
        process = psutil.Process()

        return {
            "cpu_percent": process.cpu_percent(interval=0.1),
            "memory_mb": process.memory_info().rss / 1024 / 1024,
            "num_threads": process.num_threads(),
            "num_fds": process.num_fds() if hasattr(process, "num_fds") else None,
            "system_cpu_percent": psutil.cpu_percent(interval=0.1),
            "system_memory_percent": psutil.virtual_memory().percent,
        }

    async def profile_inference(self, model_name: str, duration_seconds: float = 10.0):
        """
        Profile inference for a specific duration.

        Args:
            model_name: Name of the model being profiled
            duration_seconds: How long to profile
        """
        logger.info(f"Starting inference profiling for {model_name}")

        # Start profiling
        await self.start()

        # Wait for duration
        await asyncio.sleep(duration_seconds)

        # Stop profiling
        await self.stop()

        # Generate report
        stats = self.get_stats()
        report_path = self.config.output_dir / f"profile_{model_name}_{int(time.time())}.json"

        import json

        with open(report_path, "w") as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Profiling report saved to {report_path}")

        return stats


# Global profiler instance
_global_profiler: Optional[Profiler] = None


def init_global_profiler(config: ProfilerConfig):
    """Initialize global profiler."""
    global _global_profiler
    _global_profiler = Profiler(config)


def get_global_profiler() -> Optional[Profiler]:
    """Get global profiler instance."""
    return _global_profiler


async def start_global_profiler():
    """Start global profiler."""
    if _global_profiler:
        await _global_profiler.start()


async def stop_global_profiler():
    """Stop global profiler."""
    if _global_profiler:
        await _global_profiler.stop()
