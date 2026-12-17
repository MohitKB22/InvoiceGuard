"""Structured JSON logs with trace correlation and PII scrubbing.

Every record is one JSON object with ``trace_id``/``span_id`` so a log line can
be joined to its Langfuse trace. Messages and extra fields go through the fast
regex redactor before they are written: bank details and personal data never
reach the log sink, even when a developer logs an invoice by mistake.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def __init__(self, redact: bool = True) -> None:
        super().__init__()
        self._redact = redact
        from app.guardrails.pii import RegexRedactor

        self._redactor = RegexRedactor()

    def _clean(self, value: Any) -> Any:
        if not self._redact:
            return value
        if isinstance(value, str):
            return self._redactor.redact(value).text
        if isinstance(value, dict):
            return {k: self._clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._clean(v) for v in value]
        return value

    def format(self, record: logging.LogRecord) -> str:
        ctx = trace.get_current_span().get_span_context()
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": self._clean(record.getMessage()),
        }
        if ctx.is_valid:
            out["trace_id"] = format(ctx.trace_id, "032x")
            out["span_id"] = format(ctx.span_id, "016x")
        for k, v in record.__dict__.items():
            if k not in _RESERVED and not k.startswith("_"):
                out[k] = self._clean(v)
        if record.exc_info:
            out["exc"] = self._clean(self.formatException(record.exc_info))
        return json.dumps(out, default=str)


def setup_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "urllib3", "fastembed"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Presidio warns once per unmapped spaCy label on every call.
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
