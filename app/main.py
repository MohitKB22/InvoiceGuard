"""FastAPI application.

    uvicorn app.main:app --reload            # local, everything in memory
    docker compose -f infra/docker-compose.yml up   # api + worker + erp-mock + postgres
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.api import approvals, demo, health, invoices
from app.config import Settings, get_settings
from app.container import build_services
from app.observability.logging import setup_logging
from app.observability.tracing import setup_tracing

log = logging.getLogger("invoiceguard")


def create_app(settings: Settings | None = None, services=None) -> FastAPI:  # type: ignore[no-untyped-def]
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level, settings.log_json)
        setup_tracing(settings)
        app.state.services = services or build_services(settings)
        # A sleeping ERP service (free hosting tiers) starts waking now, not on the first invoice.
        threading.Thread(target=app.state.services.erp.ping, daemon=True).start()
        log.info("api started", extra={"version": __version__, "mode": settings.processing_mode})
        yield
        app.state.services.close()

    app = FastAPI(
        title="InvoiceGuard",
        version=__version__,
        description=(
            "Checks vendor invoices against the vendor's contract and purchase order, clears the clean ones, "
            "and routes exceptions to a person with the evidence and clause citations attached. "
            "The agent has no tool that pays or approves."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        if request.url.path not in ("/health", "/metrics"):
            log.info("request", extra={"request_id": rid, "method": request.method, "path": request.url.path,
                                       "status": response.status_code,
                                       "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", extra={"path": request.url.path})
        return JSONResponse({"detail": "internal error"}, status_code=500)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"service": "InvoiceGuard", "version": __version__, "docs": "/docs", "health": "/health"}

    app.include_router(invoices.router)
    app.include_router(approvals.router)
    app.include_router(health.router)
    app.include_router(demo.router)
    return app


app = create_app()
