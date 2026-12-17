from __future__ import annotations

import logging
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import Response

from app.api.deps import get_services, require_api_key
from app.container import Services
from app.db.repository import InvoiceRecord
from app.domain import InvoiceStatus

log = logging.getLogger(__name__)
router = APIRouter(tags=["invoices"])
MAX_BYTES = 10 * 1024 * 1024


def _summary(rec: InvoiceRecord) -> dict[str, Any]:
    return {
        "id": rec.id, "status": rec.status.value, "source": rec.source, "filename": rec.filename,
        "vendor_id": rec.vendor_id, "invoice_number": rec.invoice_number, "po_number": rec.po_number,
        "invoice_date": rec.invoice_date, "total": rec.total, "currency": rec.currency,
        "flags": [f["type"] for f in rec.flags], "created_at": rec.created_at, "updated_at": rec.updated_at,
    }


def _detail(rec: InvoiceRecord, services: Services) -> dict[str, Any]:
    screen = rec.screen or {}
    return {
        **_summary(rec),
        "flags": rec.flags,
        "checks": rec.checks,
        "decision": rec.decision,
        "draft": rec.draft,
        "extraction": rec.extraction,
        "extraction_confidence": rec.extraction_confidence,
        "extractor": rec.extractor,
        "rationale": screen.get("rationale"),
        "guardrails": {k: screen.get(k) for k in ("suspicious", "score", "rules", "pii_redacted", "redactor",
                                                   "dropped_findings")},
        "retrieval": screen.get("retrieval"),
        "latency_ms": rec.latency_ms,
        "cost_usd": rec.cost_usd,
        "error": rec.error,
        "trace_id": rec.trace_id,
        "audit": [a.model_dump() for a in services.repo.list_audit(rec.id)],
        "links": {"document": f"/invoices/{rec.id}/document", "approve": f"/approvals/{rec.id}"},
    }


def run_processing(services: Services, invoice_id: str) -> None:
    try:
        services.processor.process(invoice_id)
    except Exception as exc:
        log.exception("processing failed", extra={"invoice_id": invoice_id})
        services.processor.fail(invoice_id, exc, retry_in_s=None)


async def _accept(services: Services, background: BackgroundTasks, data: bytes, filename: str | None,
                  source: str, idempotency_key: str | None) -> tuple[InvoiceRecord, bool]:
    if len(data) > MAX_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "file larger than 10 MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "only PDF invoices are accepted")
    inline = services.settings.processing_mode == "inline"
    rec, created = services.processor.submit(data, filename=filename, source=source,
                                             idempotency_key=idempotency_key, queued=not inline)
    if created and inline:
        background.add_task(run_processing, services, rec.id)
    return rec, created


@router.post("/invoices", status_code=status.HTTP_202_ACCEPTED, summary="Upload an invoice PDF")
async def upload_invoice(
    background: BackgroundTasks,
    file: UploadFile = File(..., description="Invoice PDF"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    services: Services = Depends(get_services),
    _caller: str = Depends(require_api_key),
) -> dict[str, Any]:
    data = await file.read(MAX_BYTES + 1)
    rec, created = await _accept(services, background, data, file.filename, "upload", idempotency_key)
    return {"id": rec.id, "status": rec.status.value, "created": created, "links": {"self": f"/invoices/{rec.id}"}}


@router.post("/invoices/inbound-email", status_code=status.HTTP_202_ACCEPTED,
             summary="Inbound-email webhook (SendGrid/Mailgun style multipart; PDFs attached)")
async def inbound_email(
    request: Request,
    background: BackgroundTasks,
    services: Services = Depends(get_services),
    _caller: str = Depends(require_api_key),
) -> dict[str, Any]:
    form = await request.form()
    sender = str(form.get("from") or form.get("sender") or "unknown")
    accepted = []
    for _key, value in form.multi_items():
        if hasattr(value, "read") and (getattr(value, "filename", "") or "").lower().endswith(".pdf"):
            data = await value.read(MAX_BYTES + 1)
            rec, created = await _accept(services, background, data, value.filename, "email", None)
            accepted.append({"id": rec.id, "filename": value.filename, "created": created})
    if not accepted:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "no PDF attachments found")
    log.info("inbound email", extra={"from": sender, "attachments": len(accepted)})
    return {"accepted": accepted}


@router.get("/invoices", summary="List invoices")
def list_invoices(
    status_: InvoiceStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, le=200),
    offset: int = 0,
    services: Services = Depends(get_services),
    _caller: str = Depends(require_api_key),
) -> list[dict[str, Any]]:
    return [_summary(r) for r in services.repo.list(status_, limit, offset)]


@router.get("/invoices/{invoice_id}", summary="Invoice status, flags with clause citations, evidence and draft")
def get_invoice(invoice_id: str, services: Services = Depends(get_services),
                _caller: str = Depends(require_api_key)) -> dict[str, Any]:
    rec = services.repo.get(invoice_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "invoice not found")
    return _detail(rec, services)


@router.get("/invoices/{invoice_id}/document", summary="The original PDF")
def get_document(invoice_id: str, services: Services = Depends(get_services),
                 _caller: str = Depends(require_api_key)) -> Response:
    data = services.repo.get_document(invoice_id)
    if data is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return Response(data, media_type="application/pdf")


@router.post("/invoices/{invoice_id}/reprocess", status_code=status.HTTP_202_ACCEPTED,
             summary="Re-run a failed invoice")
def reprocess(invoice_id: str, background: BackgroundTasks, services: Services = Depends(get_services),
              _caller: str = Depends(require_api_key)) -> dict[str, Any]:
    rec = services.repo.get(invoice_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "invoice not found")
    if rec.status != InvoiceStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, f"invoice is {rec.status.value}; only failed invoices are re-run")
    services.repo.update(invoice_id, status=InvoiceStatus.QUEUED, error=None)
    if services.settings.processing_mode == "inline":
        background.add_task(run_processing, services, invoice_id)
    return {"id": invoice_id, "status": "queued"}
