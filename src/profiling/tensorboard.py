"""
TensorBoard profiling integration.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class TensorBoardProfiler:
    """
    TensorBoard profiler for ML operations.

    Integrates with PyTorch profiler to visualize:
    - Operator-level performance
    - Memory allocations
    - CUDA kernel launches
    """

    def __init__(self, config):
        self.config = config
        self.running = False
        self.log_dir = config.output_dir / "tensorboard"
        self.log_dir.mkdir(parents=True, exist_ok=True)

    async def start(self):
        """Start TensorBoard profiling."""
        logger.info(f"Starting TensorBoard profiling, logs at {self.log_dir}")
        self.running = True

    async def stop(self):
        """Stop TensorBoard profiling."""
        logger.info("Stopping TensorBoard profiling")
        self.running = False

    def log_model_graph(self, model, input_sample):
        """Log model graph to TensorBoard."""
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(self.log_dir))
            writer.add_graph(model, input_sample)
            writer.close()

            logger.info("Model graph logged to TensorBoard")
        except Exception as e:
            logger.error(f"Failed to log model graph: {e}")

    def log_profiling_trace(self, trace_path: Path):
        """Log profiling trace to TensorBoard."""
        try:
            from torch.profiler import tensorboard_trace_handler

            # Copy trace to TensorBoard log dir
            import shutil

            dest = self.log_dir / trace_path.name
            shutil.copy(trace_path, dest)

            logger.info(f"Profiling trace copied to {dest}")
        except Exception as e:
            logger.error(f"Failed to log profiling trace: {e}")


def create_tensorboard_profiler(log_dir: str = "./tensorboard_logs"):
    """
    Create a PyTorch profiler configured for TensorBoard.

    Args:
        log_dir: Directory to save TensorBoard logs

    Returns:
        Configured profiler instance
    """
    try:
        import torch

        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
    except Exception as e:
        logger.error(f"Failed to create TensorBoard profiler: {e}")
        return None
