"""
CPU profiler using py-spy.
"""

import asyncio
import logging
import subprocess
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class CPUProfiler:
    """
    CPU profiler using py-spy.

    Captures CPU profiles and generates flame graphs.
    """

    def __init__(self, config):
        self.config = config
        self.running = False
        self.process = None

    async def start(self):
        """Start CPU profiling."""
        logger.info("Starting CPU profiling with py-spy")
        self.running = True

        # Start py-spy in background
        output_file = self.config.output_dir / "cpu_profile.svg"
        pid = os.getpid()

        try:
            # Note: py-spy requires elevated privileges
            self.process = subprocess.Popen(
                [
                    "py-spy",
                    "record",
                    "-o",
                    str(output_file),
                    "-f",
                    "flamegraph",
                    "-r",
                    str(self.config.cpu_sample_frequency),
                    "-p",
                    str(pid),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            logger.info(f"py-spy started, output will be saved to {output_file}")
        except FileNotFoundError:
            logger.error("py-spy not found. Install with: pip install py-spy")
        except Exception as e:
            logger.error(f"Failed to start py-spy: {e}")

    async def stop(self):
        """Stop CPU profiling."""
        if not self.running:
            return

        logger.info("Stopping CPU profiling")
        self.running = False

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def get_stats(self):
        """Get CPU profiling statistics."""
        return {
            "running": self.running,
            "sample_frequency": self.config.cpu_sample_frequency,
        }


def profile_function(func, duration_seconds: int = 10, output_path: str = "./profile.svg"):
    """
    Profile a function with py-spy.

    Args:
        func: Function to profile
        duration_seconds: How long to profile
        output_path: Where to save the flame graph
    """
    import subprocess
    import os

    pid = os.getpid()

    # Start py-spy in background
    process = subprocess.Popen(
        ["py-spy", "record", "-o", output_path, "-f", "flamegraph", "-d", str(duration_seconds), "-p", str(pid)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Run the function
    result = func()

    # Wait for profiling to complete
    process.wait()

    logger.info(f"Profile saved to {output_path}")

    return result
