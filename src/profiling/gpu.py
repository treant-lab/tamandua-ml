"""
GPU profiling for ML operations.
"""

import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class GPUProfiler:
    """
    GPU profiler using NVIDIA tools.

    Integrates with:
    - nvprof/nsys for profiling
    - CUDA events for timing
    - PyTorch profiler
    """

    def __init__(self, config):
        self.config = config
        self.running = False
        self.has_cuda = False

        # Check for CUDA availability
        try:
            import torch

            self.has_cuda = torch.cuda.is_available()
            if self.has_cuda:
                logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        except ImportError:
            logger.warning("PyTorch not available, GPU profiling disabled")

    async def start(self):
        """Start GPU profiling."""
        if not self.has_cuda:
            logger.warning("CUDA not available, skipping GPU profiling")
            return

        logger.info("Starting GPU profiling")
        self.running = True

        # Start PyTorch profiler if available
        try:
            import torch

            self.profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
                on_trace_ready=self._on_trace_ready,
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
            )
            self.profiler.start()
        except Exception as e:
            logger.error(f"Failed to start PyTorch profiler: {e}")

    async def stop(self):
        """Stop GPU profiling."""
        if not self.running:
            return

        logger.info("Stopping GPU profiling")
        self.running = False

        if hasattr(self, "profiler"):
            try:
                self.profiler.stop()
            except Exception as e:
                logger.error(f"Failed to stop PyTorch profiler: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get GPU statistics."""
        if not self.has_cuda:
            return {}

        try:
            import torch

            stats = {}

            for i in range(torch.cuda.device_count()):
                stats[f"gpu_{i}"] = {
                    "name": torch.cuda.get_device_name(i),
                    "memory_allocated_mb": torch.cuda.memory_allocated(i) / 1024 / 1024,
                    "memory_reserved_mb": torch.cuda.memory_reserved(i) / 1024 / 1024,
                    "utilization": self._get_gpu_utilization(i),
                }

            return stats
        except Exception as e:
            logger.error(f"Failed to get GPU stats: {e}")
            return {}

    def _get_gpu_utilization(self, device_id: int) -> Optional[float]:
        """Get GPU utilization percentage."""
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            pynvml.nvmlShutdown()
            return util.gpu
        except Exception:
            return None

    def _on_trace_ready(self, prof):
        """Callback when trace is ready."""
        try:
            output_path = self.config.output_dir / "gpu_trace.json"
            prof.export_chrome_trace(str(output_path))
            logger.info(f"GPU trace exported to {output_path}")
        except Exception as e:
            logger.error(f"Failed to export trace: {e}")


def profile_gpu_memory():
    """Get current GPU memory usage."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}

        memory_stats = {}
        for i in range(torch.cuda.device_count()):
            memory_stats[f"gpu_{i}"] = {
                "allocated_mb": torch.cuda.memory_allocated(i) / 1024 / 1024,
                "reserved_mb": torch.cuda.memory_reserved(i) / 1024 / 1024,
                "max_allocated_mb": torch.cuda.max_memory_allocated(i) / 1024 / 1024,
            }

        return memory_stats
    except Exception as e:
        logger.error(f"Failed to get GPU memory: {e}")
        return {}
