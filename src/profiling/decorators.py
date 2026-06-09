"""
Profiling decorators for easy instrumentation.
"""

import functools
import time
import logging
from typing import Callable, Any
import tracemalloc

logger = logging.getLogger(__name__)


def profile_time(func: Callable) -> Callable:
    """
    Decorator to profile function execution time.

    Usage:
        @profile_time
        def my_function():
            ...
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()

        duration_ms = (end_time - start_time) * 1000
        logger.info(f"{func.__name__} took {duration_ms:.2f}ms")

        return result

    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = await func(*args, **kwargs)
        end_time = time.perf_counter()

        duration_ms = (end_time - start_time) * 1000
        logger.info(f"{func.__name__} took {duration_ms:.2f}ms")

        return result

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return wrapper


def profile_memory(func: Callable) -> Callable:
    """
    Decorator to profile function memory usage.

    Usage:
        @profile_memory
        def my_function():
            ...
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        tracemalloc.start()

        result = func(*args, **kwargs)

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        logger.info(
            f"{func.__name__} memory usage: current={current / 1024 / 1024:.2f}MB, "
            f"peak={peak / 1024 / 1024:.2f}MB"
        )

        return result

    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        tracemalloc.start()

        result = await func(*args, **kwargs)

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        logger.info(
            f"{func.__name__} memory usage: current={current / 1024 / 1024:.2f}MB, "
            f"peak={peak / 1024 / 1024:.2f}MB"
        )

        return result

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return wrapper


def profile_cpu(frequency: int = 99):
    """
    Decorator to profile CPU usage with py-spy.

    Args:
        frequency: Sampling frequency in Hz

    Usage:
        @profile_cpu(frequency=100)
        def my_function():
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # In production, integrate with py-spy
            # For now, just time the function
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()

            duration_ms = (end_time - start_time) * 1000
            logger.info(f"{func.__name__} CPU profile: {duration_ms:.2f}ms")

            return result

        return wrapper

    return decorator


import asyncio
