"""OpenTelemetry tracing with gen_ai.* attributes (OTel GenAI conventions are still 'Development' -- pin versions).
Exports via OTLP/HTTP only when OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. Grafana Cloud); otherwise spans are no-ops."""
from __future__ import annotations

import logging
import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

log = logging.getLogger("gateway.telemetry")
_tracer = trace.get_tracer("llm-gateway")


def setup_tracing(service_name: str = "llm-gateway") -> bool:
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return False
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)
        global _tracer
        _tracer = trace.get_tracer("llm-gateway")
        log.info("OTLP tracing enabled -> %s", endpoint)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("tracing setup failed: %s", e)
        return False


def start_span(name: str, **attrs):
    return _tracer.start_span(name, attributes={k: v for k, v in attrs.items() if v is not None})


def finish_span(span, **attrs) -> None:
    for k, v in attrs.items():
        if v is not None:
            span.set_attribute(k, v)
    span.end()
