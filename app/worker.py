"""Queue worker: claims queued invoices from Postgres and runs the agent on them.

    python -m app.worker

Claims use SELECT ... FOR UPDATE SKIP LOCKED, so scale by adding replicas.
Failures are retried with exponential backoff up to WORKER_MAX_ATTEMPTS, then
marked failed for a human (POST /invoices/{id}/reprocess re-runs them).
"""

from __future__ import annotations

import logging
import signal
import time

from app.config import get_settings
from app.container import build_services
from app.observability.logging import setup_logging
from app.observability.tracing import setup_tracing

log = logging.getLogger("invoiceguard.worker")


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    setup_tracing(settings.model_copy(update={"service_name": "invoiceguard-worker"}))
    if not settings.use_database:
        raise SystemExit("the worker needs DATABASE_URL (the queue lives in Postgres)")
    services = build_services(settings)
    stop = False

    def _stop(*_: object) -> None:
        nonlocal stop
        stop = True
        log.info("shutdown requested; finishing current invoice")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info("worker started", extra={"backends": services.backends()})
    while not stop:
        rec = services.repo.claim_next()
        if rec is None:
            time.sleep(settings.worker_poll_interval_s)
            continue
        try:
            services.processor.process(rec.id)
        except Exception as exc:
            log.exception("processing failed", extra={"invoice_id": rec.id, "attempt": rec.attempts})
            retry = 2 ** rec.attempts if rec.attempts < settings.worker_max_attempts else None
            services.processor.fail(rec.id, exc, retry_in_s=retry)
    services.close()


if __name__ == "__main__":
    main()
