"""Public demo: run one of the bundled synthetic invoices through the real pipeline.

Enabled with DEMO_ENABLED=true. No uploads and no approvals are possible here, so
the endpoint cannot be used to push arbitrary documents through the service or to
write anything to the ERP except via the normal rule check on synthetic data.
Running the same sample twice is itself a demo: the second run is flagged as a
duplicate.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_services
from app.api.invoices import _detail
from app.config import ROOT
from app.container import Services

router = APIRouter(prefix="/demo", tags=["demo"])
GOLDEN = ROOT / "data" / "golden"


def _labels() -> list[dict[str, Any]]:
    path = GOLDEN / "labels.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _enabled(services: Services = Depends(get_services)) -> Services:
    if not services.settings.demo_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "demo disabled")
    return services


@router.get("/samples", summary="Bundled synthetic invoices and what each one should trigger")
def samples(_: Services = Depends(_enabled)) -> list[dict[str, Any]]:
    return [{"id": r["id"], "scenario": r["scenario"], "layout": r["layout"], "vendor_id": r["vendor_id"],
             "expected_outcome": r["expected_outcome"], "expected_flags": [f["type"] for f in r["expected_flags"]]}
            for r in _labels()]


@router.post("/samples/{sample_id}", summary="Process a bundled invoice and return the full result")
def run_sample(sample_id: str, services: Services = Depends(_enabled)) -> dict[str, Any]:
    row = next((r for r in _labels() if r["id"] == sample_id.upper()), None)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown sample")
    content = (GOLDEN / row["file"]).read_bytes()
    rec, _ = services.processor.submit(content, filename=row["file"], source="demo", idempotency_key=None, queued=False)
    try:
        out = services.processor.process(rec.id)
    except Exception as exc:
        services.processor.fail(rec.id, exc, retry_in_s=None)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "processing failed") from exc
    return {"sample": {"id": row["id"], "scenario": row["scenario"], "expected_outcome": row["expected_outcome"],
                       "expected_flags": row["expected_flags"]},
            "result": _detail(out, services)}
