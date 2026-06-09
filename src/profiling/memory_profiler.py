"""
Memory profiler for ML service.
"""

import asyncio
import logging
import psutil
import tracemalloc
from typing import Dict, Any

logger = logging.getLogger(__name__)


class MemoryProfiler:
    """
    Memory profiler tracking allocations and leaks.
    """

    def __init__(self, config):
        self.config = config
        self.running = False
        self.snapshots = []

    async def start(self):
        """Start memory profiling."""
        logger.info("Starting memory profiling")
        self.running = True

        # Start tracemalloc
        tracemalloc.start()

        # Start periodic snapshot task
        asyncio.create_task(self._snapshot_loop())

    async def stop(self):
        """Stop memory profiling."""
        logger.info("Stopping memory profiling")
        self.running = False

        # Stop tracemalloc
        tracemalloc.stop()

    async def _snapshot_loop(self):
        """Periodically capture memory snapshots."""
        while self.running:
            snapshot = tracemalloc.take_snapshot()
            self.snapshots.append(snapshot)

            # Keep only last 100 snapshots
            if len(self.snapshots) > 100:
                self.snapshots.pop(0)

            await asyncio.sleep(self.config.memory_sample_interval)

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        if not tracemalloc.is_tracing():
            return {}

        current, peak = tracemalloc.get_traced_memory()
        snapshot = tracemalloc.take_snapshot()
        top_stats = snapshot.statistics("lineno")

        process = psutil.Process()
        memory_info = process.memory_info()

        return {
            "current_mb": current / 1024 / 1024,
            "peak_mb": peak / 1024 / 1024,
            "rss_mb": memory_info.rss / 1024 / 1024,
            "vms_mb": memory_info.vms / 1024 / 1024,
            "top_allocations": [
                {
                    "file": str(stat.traceback),
                    "size_mb": stat.size / 1024 / 1024,
                    "count": stat.count,
                }
                for stat in top_stats[:10]
            ],
        }

    def compare_snapshots(self, index1: int = -2, index2: int = -1):
        """
        Compare two memory snapshots to detect leaks.

        Args:
            index1: First snapshot index (default: second to last)
            index2: Second snapshot index (default: last)

        Returns:
            List of differences
        """
        if len(self.snapshots) < 2:
            return []

        snapshot1 = self.snapshots[index1]
        snapshot2 = self.snapshots[index2]

        top_stats = snapshot2.compare_to(snapshot1, "lineno")

        return [
            {
                "file": str(stat.traceback),
                "size_diff_mb": stat.size_diff / 1024 / 1024,
                "count_diff": stat.count_diff,
            }
            for stat in top_stats[:10]
        ]


def capture_heap_dump(output_path: str = "./heap_dump.json"):
    """
    Capture a heap dump with detailed allocation information.

    Args:
        output_path: Where to save the dump
    """
    if not tracemalloc.is_tracing():
        tracemalloc.start()

    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics("lineno")

    import json

    dump = {
        "timestamp": time.time(),
        "allocations": [
            {
                "file": str(stat.traceback),
                "line": stat.traceback[0].lineno if stat.traceback else 0,
                "size_mb": stat.size / 1024 / 1024,
                "count": stat.count,
            }
            for stat in top_stats
        ],
    }

    with open(output_path, "w") as f:
        json.dump(dump, f, indent=2)

    logger.info(f"Heap dump saved to {output_path}")


import time
