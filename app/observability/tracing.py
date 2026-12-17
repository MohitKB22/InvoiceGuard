"""OpenTelemetry tracing, exported to Langfuse over OTLP/HTTP.

Langfuse accepts OTLP at ``{LANGFUSE_HOST}/api/public/otel`` with basic auth
(public key : secret key). Model calls carry the GenAI semantic-convention
attributes (``gen_ai.*``) so Langfuse shows them as generations with token
usage. Without keys the tracer is a no-op (or prints spans if OTEL_CONSOLE=1).
"""

from __future__ import annotations

import base64
import contextlib
import logging
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from app.config import Settings

log = logging.getLogger(__name__)
_configured = False


def setup_tracing(settings: Settings) -> None:
    global _configured
    if _configured:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
    exporter = None
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        token = base64.b64encode(
            f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
        ).decode()
        exporter = OTLPSpanExporter(
            endpoint=settings.langfuse_host.rstrip("/") + "/api/public/otel/v1/traces",
            headers={"Authorization": f"Basic {token}"},
        )
        log.info("tracing: exporting to Langfuse at %s", settings.langfuse_host)
    elif settings.otel_exporter_otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
    elif settings.otel_console:
        exporter = ConsoleSpanExporter()
    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _configured = True


def tracer() -> trace.Tracer:
    return trace.get_tracer("invoiceguard")


@contextlib.contextmanager
def span(name: str, **attrs: Any) -> Iterator[trace.Span]:
    with tracer().start_as_current_span(name) as s:
        for k, v in attrs.items():
            if v is not None:
                s.set_attribute(k, v if isinstance(v, (str, bool, int, float)) else str(v))
        yield s


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
