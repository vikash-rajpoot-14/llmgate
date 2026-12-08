"""Optional OpenTelemetry export. Disabled unless ``LLMGATE_OTEL_ENABLED`` is true.

Instrumentation wraps the FastAPI app. It does not change the chat pipeline.
Spans are exported only when ``LLMGATE_OTEL_ENDPOINT`` is set.
"""

from __future__ import annotations

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from llmgate.config import Settings

_provider_ready = False
_instrumented: set[int] = set()


def setup_tracing(app: FastAPI, settings: Settings) -> None:
    """Turn on FastAPI tracing when LLMGATE_OTEL_ENABLED is true.

    Args:
        app: App to instrument. Instrumentation is skipped if this app was already instrumented.
        settings: Reads otel_enabled, otel_endpoint, and service_name.

    Returns:
        Nothing. With no endpoint the provider exists but does not export.

    Raises:
        Nothing.
    """
    global _provider_ready
    if not settings.otel_enabled:
        return
    if not _provider_ready:
        provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
        if settings.otel_endpoint:
            exporter = OTLPSpanExporter(endpoint=settings.otel_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _provider_ready = True
    if id(app) not in _instrumented:
        FastAPIInstrumentor.instrument_app(app)
        _instrumented.add(id(app))
