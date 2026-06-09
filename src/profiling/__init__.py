"""
Tamandua ML Service - Performance Profiling

Provides comprehensive profiling for ML operations:
- CPU profiling with py-spy
- Memory profiling with memory_profiler
- GPU profiling with nvprof/nsys
- Line-level profiling with line_profiler
- TensorBoard integration
"""

from .profiler import Profiler, ProfilerConfig
from .decorators import profile_cpu, profile_memory, profile_time
from .gpu import GPUProfiler
from .tensorboard import TensorBoardProfiler

__all__ = [
    "Profiler",
    "ProfilerConfig",
    "profile_cpu",
    "profile_memory",
    "profile_time",
    "GPUProfiler",
    "TensorBoardProfiler",
]
