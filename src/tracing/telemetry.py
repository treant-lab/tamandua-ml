"""
OpenTelemetry distributed tracing setup for Tamandua ML Service.

Provides:
- OTLP/gRPC exporter to Jaeger
- Trace context propagation from HTTP headers
- Automatic instrumentation for FastAPI
- Custom spans for ML operations
- Sampling strategy (always sample errors, 1% success)
"""

import os
import logging
from typing import Optional, Dict, Any
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider, sampling
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION, SERVICE_INSTANCE_ID
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.context import Context

logger = logging.getLogger(__name__)


class ErrorAwareSampler(sampling.Sampler):
    """
    Custom sampler that always samples errors and applies ratio-based sampling for success.

    This ensures all errors are traced while keeping successful operations at 1% sample rate.
    """

    def __init__(self, success_rate: float = 0.01):
        self.success_sampler = sampling.TraceIdRatioBased(success_rate)
        self.always_on = sampling.ALWAYS_ON

    def should_sample(
        self,
        parent_context: Optional[Context],
        trace_id: int,
        name: str,
        kind: trace.SpanKind = None,
        attributes: Dict[str, Any] = None,
        links: Any = None,
        trace_state: Any = None,
    ) -> sampling.SamplingResult:
        # Check if this is an error span
        if attributes and attributes.get("error", False):
            return self.always_on.should_sample(
                parent_context, trace_id, name, kind, attributes, links, trace_state
            )

        # Use ratio-based sampling for non-errors
        return self.success_sampler.should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )

    def get_description(self) -> str:
        return f"ErrorAwareSampler(success_rate={self.success_sampler._rate})"


def init_tracing(
    service_name: str = "tamandua-ml",
    service_version: str = "0.2.0",
    otlp_endpoint: str = "http://localhost:4317",
    sample_rate_success: float = 0.01,
    always_sample_errors: bool = True,
) -> None:
    """
    Initialize OpenTelemetry tracing with OTLP exporter.

    Args:
        service_name: Name of the service
        service_version: Version of the service
        otlp_endpoint: OTLP gRPC endpoint (e.g., http://localhost:4317)
        sample_rate_success: Sample rate for successful operations (0.0-1.0)
        always_sample_errors: Always sample error spans
    """
    # Get configuration from environment
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", otlp_endpoint)

    logger.info(
        f"Initializing distributed tracing: endpoint={otlp_endpoint}, "
        f"service={service_name}, sample_rate={sample_rate_success}"
    )

    # Create resource with service metadata
    resource = Resource.create({
        SERVICE_NAME: service_name,
        SERVICE_VERSION: service_version,
        SERVICE_INSTANCE_ID: os.getenv("HOSTNAME", "unknown"),
        "deployment.environment": os.getenv("ENV", "production"),
    })

    # Create sampler
    if always_sample_errors:
        sampler = sampling.ParentBased(
            root=ErrorAwareSampler(success_rate_success)
        )
    else:
        sampler = sampling.ParentBased(
            root=sampling.TraceIdRatioBased(sample_rate_success)
        )

    # Create tracer provider
    tracer_provider = TracerProvider(
        resource=resource,
        sampler=sampler,
    )

    # Create OTLP exporter
    otlp_exporter = OTLPSpanExporter(
        endpoint=otlp_endpoint,
        insecure=True,  # Use TLS in production
    )

    # Add batch span processor
    span_processor = BatchSpanProcessor(otlp_exporter)
    tracer_provider.add_span_processor(span_processor)

    # Set global tracer provider
    trace.set_tracer_provider(tracer_provider)

    # Instrument FastAPI automatically
    FastAPIInstrumentor.instrument()

    # Instrument httpx for outbound HTTP calls
    HTTPXClientInstrumentor().instrument()

    logger.info("Distributed tracing initialized successfully")


def shutdown_tracing() -> None:
    """Shutdown tracing and flush pending spans."""
    logger.info("Shutting down distributed tracing")
    trace.get_tracer_provider().shutdown()


def extract_trace_context(headers: Dict[str, str]) -> Optional[Context]:
    """
    Extract trace context from HTTP headers.

    Args:
        headers: HTTP headers dictionary

    Returns:
        OpenTelemetry Context with trace parent info, or None
    """
    propagator = TraceContextTextMapPropagator()

    # Extract context from traceparent header
    context = propagator.extract(headers)

    return context


@contextmanager
def create_span(
    name: str,
    kind: trace.SpanKind = trace.SpanKind.INTERNAL,
    attributes: Optional[Dict[str, Any]] = None,
):
    """
    Create a new span for custom instrumentation.

    Args:
        name: Span name
        kind: Span kind (INTERNAL, SERVER, CLIENT, etc.)
        attributes: Initial span attributes

    Usage:
        with create_span("model_inference", attributes={"model": "smell"}):
            result = model.predict(data)
    """
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span(name, kind=kind) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)

        try:
            yield span
        except Exception as e:
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            span.set_attribute("error", True)
            span.set_attribute("exception.type", type(e).__name__)
            span.set_attribute("exception.message", str(e))
            raise


def add_span_attribute(key: str, value: Any) -> None:
    """
    Add an attribute to the current span.

    Args:
        key: Attribute key
        value: Attribute value
    """
    span = trace.get_current_span()
    if span.is_recording():
        span.set_attribute(key, value)


def add_span_event(name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
    """
    Add an event to the current span.

    Args:
        name: Event name
        attributes: Event attributes
    """
    span = trace.get_current_span()
    if span.is_recording():
        span.add_event(name, attributes=attributes or {})


def set_span_error(error: Exception) -> None:
    """
    Mark the current span as error.

    Args:
        error: Exception that occurred
    """
    span = trace.get_current_span()
    if span.is_recording():
        span.set_status(trace.Status(trace.StatusCode.ERROR, str(error)))
        span.set_attribute("error", True)
        span.set_attribute("exception.type", type(error).__name__)
        span.set_attribute("exception.message", str(error))
