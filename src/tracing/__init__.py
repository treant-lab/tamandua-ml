"""
OpenTelemetry distributed tracing for Tamandua ML Service.
"""

from .telemetry import init_tracing, shutdown_tracing, extract_trace_context, create_span

__all__ = ["init_tracing", "shutdown_tracing", "extract_trace_context", "create_span"]
