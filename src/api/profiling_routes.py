"""
Profiling API routes for ML service.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import asyncio

from ..profiling import get_global_profiler, Profiler, ProfilerConfig

router = APIRouter(prefix="/api/profiling", tags=["profiling"])


class ProfilingStartRequest(BaseModel):
    """Request to start profiling."""

    duration: int = 30  # seconds
    model: Optional[str] = None


class ProfilingResponse(BaseModel):
    """Response from profiling operations."""

    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None


@router.post("/start", response_model=ProfilingResponse)
async def start_profiling(request: ProfilingStartRequest):
    """
    Start profiling for a specified duration.

    Args:
        request: Profiling configuration

    Returns:
        Success status and message
    """
    profiler = get_global_profiler()

    if not profiler:
        raise HTTPException(status_code=500, detail="Profiler not initialized")

    try:
        await profiler.start()

        # Schedule stop after duration
        asyncio.create_task(_stop_after_duration(profiler, request.duration))

        return ProfilingResponse(
            success=True,
            message=f"Profiling started for {request.duration} seconds",
            data={"duration": request.duration, "model": request.model},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start profiling: {str(e)}")


@router.post("/stop", response_model=ProfilingResponse)
async def stop_profiling():
    """
    Stop profiling.

    Returns:
        Success status and statistics
    """
    profiler = get_global_profiler()

    if not profiler:
        raise HTTPException(status_code=500, detail="Profiler not initialized")

    try:
        stats = profiler.get_stats()
        await profiler.stop()

        return ProfilingResponse(success=True, message="Profiling stopped", data=stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to stop profiling: {str(e)}")


@router.get("/stats", response_model=Dict[str, Any])
async def get_profiling_stats():
    """
    Get current profiling statistics.

    Returns:
        Profiling statistics including CPU, memory, and GPU metrics
    """
    profiler = get_global_profiler()

    if not profiler:
        raise HTTPException(status_code=500, detail="Profiler not initialized")

    try:
        return profiler.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@router.get("/gpu", response_model=Dict[str, Any])
async def get_gpu_stats():
    """
    Get GPU profiling statistics.

    Returns:
        GPU memory and utilization metrics
    """
    from ..profiling.gpu import profile_gpu_memory

    try:
        return profile_gpu_memory()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get GPU stats: {str(e)}")


@router.post("/heap-dump", response_model=ProfilingResponse)
async def capture_heap_dump():
    """
    Capture a heap dump for memory analysis.

    Returns:
        Path to heap dump file
    """
    from ..profiling.memory_profiler import capture_heap_dump
    import time

    try:
        output_path = f"./profiling_output/heap_dump_{int(time.time())}.json"
        capture_heap_dump(output_path)

        return ProfilingResponse(
            success=True, message="Heap dump captured", data={"path": output_path}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to capture heap dump: {str(e)}")


@router.get("/memory-leaks", response_model=Dict[str, Any])
async def check_memory_leaks():
    """
    Check for potential memory leaks.

    Returns:
        List of growing memory allocations
    """
    profiler = get_global_profiler()

    if not profiler or not profiler.memory_profiler:
        raise HTTPException(status_code=500, detail="Memory profiler not enabled")

    try:
        diffs = profiler.memory_profiler.compare_snapshots()
        return {"leaks": diffs, "count": len(diffs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to check leaks: {str(e)}")


async def _stop_after_duration(profiler: Profiler, duration: int):
    """
    Stop profiler after specified duration.

    Args:
        profiler: Profiler instance
        duration: Duration in seconds
    """
    await asyncio.sleep(duration)
    await profiler.stop()
