from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import __version__
from app.api.deps import get_services, require_api_key
from app.container import Services

router = APIRouter(tags=["ops"])


@router.get("/health", summary="Liveness and dependency status")
def health(services: Services = Depends(get_services)) -> dict[str, Any]:
    from app.db.session import ping

    db_ok = ping(services.engine) if services.engine is not None else True
    erp_ok = services.erp.ping()
    return {
        "status": "ok" if db_ok and erp_ok else "degraded",
        "version": __version__,
        "checks": {"database": db_ok, "erp": erp_ok, "clauses_indexed": services.retriever.store.count()},
        "backends": services.backends(),
    }


@router.get("/metrics", summary="Prometheus metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/stats", summary="Operational summary: auto-clear share, p95 latency, cost per invoice")
def stats(services: Services = Depends(get_services), _caller: str = Depends(require_api_key)) -> dict[str, Any]:
    return services.repo.stats()
