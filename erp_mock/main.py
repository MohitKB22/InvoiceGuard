"""HTTP face of the mock ERP, run as its own service (port 8100 in compose).

    uvicorn erp_mock.main:app --port 8100

Env:
  ERP_SEED_PATH          seed JSON (default data/golden/erp_seed.json)
  ERP_MOCK_API_KEY       if set, requests need header X-ERP-Key
  ERP_MOCK_LATENCY_MS    added latency per request, to feel like a legacy system
  ERP_MOCK_FAILURE_RATE  0..1 share of requests that fail with 503 (resilience testing)
"""

from __future__ import annotations

import asyncio
import os
import random
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from erp_mock.store import ERPError, ERPStore

ROOT = Path(__file__).resolve().parent.parent
SEED = Path(os.getenv("ERP_SEED_PATH", ROOT / "data" / "golden" / "erp_seed.json"))
API_KEY = os.getenv("ERP_MOCK_API_KEY")
LATENCY_MS = float(os.getenv("ERP_MOCK_LATENCY_MS", "0"))
FAILURE_RATE = float(os.getenv("ERP_MOCK_FAILURE_RATE", "0"))

store = ERPStore.from_file(SEED)
app = FastAPI(title="Mock ERP", version="0.1.0", description="Vendors, POs and posted invoices.")


class Basis(BaseModel):
    kind: Literal["rule_check", "human"]
    reference: str = Field(min_length=1)
    actor: str = Field(min_length=1)


class PostLine(BaseModel):
    sku: str | None = None
    quantity: Decimal


class PostInvoice(BaseModel):
    vendor_id: str
    invoice_number: str
    po_number: str | None = None
    invoice_date: str
    total: Decimal
    lines: list[PostLine] = Field(default_factory=list)
    approval_basis: Basis


def _auth(x_erp_key: str | None = Header(default=None)) -> None:
    if API_KEY and x_erp_key != API_KEY:
        raise HTTPException(status_code=401, detail="bad ERP key")


@app.middleware("http")
async def legacy_behaviour(request: Request, call_next):  # type: ignore[no-untyped-def]
    if request.url.path != "/health":
        if LATENCY_MS:
            await asyncio.sleep(LATENCY_MS / 1000)
        if FAILURE_RATE and random.random() < FAILURE_RATE:
            return JSONResponse({"detail": "ERP temporarily unavailable"}, status_code=503)
    return await call_next(request)


@app.exception_handler(ERPError)
async def erp_error(_: Request, exc: ERPError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "vendors": len(store.vendors), "purchase_orders": len(store.pos)}


@app.get("/vendors", dependencies=[Depends(_auth)])
def list_vendors(tax_id: str | None = None, name: str | None = None) -> list[dict[str, Any]]:
    if tax_id or name:
        v = store.find_vendor(tax_id=tax_id, name=name)
        return [v] if v else []
    return store.list_vendors()


@app.get("/vendors/{vendor_id}", dependencies=[Depends(_auth)])
def get_vendor(vendor_id: str) -> dict[str, Any]:
    v = store.get_vendor(vendor_id)
    if not v:
        raise HTTPException(404, "vendor not found")
    return v


@app.get("/purchase-orders/{po_number}", dependencies=[Depends(_auth)])
def get_po(po_number: str) -> dict[str, Any]:
    po = store.get_po(po_number)
    if not po:
        raise HTTPException(404, "purchase order not found")
    return po


@app.get("/invoices", dependencies=[Depends(_auth)])
def list_invoices(vendor_id: str, invoice_number: str | None = None) -> list[dict[str, Any]]:
    return store.list_posted_invoices(vendor_id, invoice_number)


@app.post("/invoices", status_code=201, dependencies=[Depends(_auth)])
def post_invoice(body: PostInvoice) -> dict[str, Any]:
    return store.post_invoice(body.model_dump(mode="json"))


@app.post("/invoices/hold", status_code=201, dependencies=[Depends(_auth)])
def hold_invoice(body: PostInvoice) -> dict[str, Any]:
    return store.hold_invoice(body.model_dump(mode="json"))


@app.post("/admin/reset", dependencies=[Depends(_auth)])
def reset() -> dict[str, str]:
    store.reset()
    return {"status": "reset"}
