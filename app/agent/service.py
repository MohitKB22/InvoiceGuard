"""Run the graph for an invoice, persist the outcome, resume it after a human decision."""

from __future__ import annotations

import hashlib
import logging
import time
from decimal import Decimal
from typing import Any

from langgraph.types import Command

from app.db.repository import InvoiceRecord, InvoiceRepository
from app.domain import TERMINAL_STATUSES, ApprovalRequest, InvoiceStatus
from app.observability import metrics
from app.observability.cost import start_ledger
from app.observability.tracing import current_trace_id, span

log = logging.getLogger(__name__)


class ReviewConflict(RuntimeError):
    """The invoice is not waiting for a decision (already decided, or still processing)."""


class InvoiceProcessor:
    def __init__(self, repo: InvoiceRepository, graph: Any) -> None:
        self.repo, self.graph = repo, graph

    def submit(self, content: bytes, *, filename: str | None, source: str, idempotency_key: str | None,
               queued: bool) -> tuple[InvoiceRecord, bool]:
        sha = hashlib.sha256(content).hexdigest()
        rec, created = self.repo.create(source=source, filename=filename, file_sha256=sha, content=content,
                                        idempotency_key=idempotency_key, status=InvoiceStatus.QUEUED)
        if created:
            self.repo.add_audit(rec.id, "received", f"channel:{source}", {"filename": filename, "sha256": sha})
        return rec, created

    @staticmethod
    def _config(invoice_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": invoice_id}}

    def _persist(self, invoice_id: str, state: dict[str, Any], started: float, ledger_cost: float | None,
                 status: InvoiceStatus) -> InvoiceRecord:
        ext = state.get("extraction") or {}
        meta = state.get("extraction_meta") or {}
        fields: dict[str, Any] = {
            "status": status,
            "extraction": ext or None,
            "extraction_confidence": meta.get("confidence"),
            "extractor": meta.get("extractor"),
            "flags": state.get("flags", []),
            "checks": state.get("checks", []),
            "decision": state.get("decision"),
            "draft": state.get("draft"),
            "screen": {**(state.get("screen") or {}), "rationale": state.get("rationale"),
                       "reasoner": state.get("reasoner"), "retrieval": state.get("retrieval"),
                       "dropped_findings": state.get("dropped_findings", []),
                       "extraction_attempts": meta.get("attempts", [])},
            "vendor_id": (state.get("vendor") or {}).get("vendor_id"),
            "invoice_number": ext.get("invoice_number"),
            "po_number": ext.get("po_number"),
            "invoice_date": ext.get("invoice_date"),
            "total": Decimal(ext["total"]) if ext.get("total") is not None else None,
            "currency": ext.get("currency"),
            "error": None,
        }
        if started:
            fields["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if ledger_cost is not None:
            fields["cost_usd"] = ledger_cost
        return self.repo.update(invoice_id, **fields)

    def process(self, invoice_id: str) -> InvoiceRecord:
        rec = self.repo.get(invoice_id)
        if rec is None:
            raise LookupError(invoice_id)
        if rec.status in TERMINAL_STATUSES or rec.status == InvoiceStatus.NEEDS_REVIEW:
            return rec
        if rec.status != InvoiceStatus.PROCESSING:
            rec = self.repo.update(invoice_id, status=InvoiceStatus.PROCESSING, attempts=rec.attempts + 1)
        ledger = start_ledger()
        t0 = time.perf_counter()
        with span("invoice.process", **{"ig.invoice_id": invoice_id, "langfuse.session.id": invoice_id,
                                        "langfuse.trace.name": "invoice.process"}):
            self.repo.update(invoice_id, trace_id=current_trace_id())
            self.graph.invoke({"invoice_id": invoice_id, "seq": rec.seq, "file_sha256": rec.file_sha256},
                              self._config(invoice_id))
            snap = self.graph.get_state(self._config(invoice_id))
            state = dict(snap.values)
            waiting = bool(snap.next)
            status = InvoiceStatus.NEEDS_REVIEW if waiting else InvoiceStatus(state["decision"]["outcome"])
            out = self._persist(invoice_id, state, t0, ledger.cost_usd, status)
        metrics.INVOICES.labels(status.value).inc()
        metrics.INVOICE_SECONDS.observe(time.perf_counter() - t0)
        metrics.INVOICE_COST.observe(ledger.cost_usd)
        self.repo.add_audit(invoice_id, "processed", "invoiceguard",
                            {"status": status.value, "flags": [f["type"] for f in state.get("flags", [])],
                             "extractor": out.extractor, "cost_usd": ledger.cost_usd})
        log.info("invoice processed", extra={"invoice_id": invoice_id, "status": status.value,
                                             "latency_ms": out.latency_ms, "cost_usd": ledger.cost_usd})
        return out

    def resume(self, invoice_id: str, approval: ApprovalRequest) -> InvoiceRecord:
        rec = self.repo.get(invoice_id)
        if rec is None:
            raise LookupError(invoice_id)
        if rec.status != InvoiceStatus.NEEDS_REVIEW:
            raise ReviewConflict(f"invoice is {rec.status.value}, not waiting for review")
        snap = self.graph.get_state(self._config(invoice_id))
        if not snap.next:
            raise ReviewConflict("no paused review found for this invoice; reprocess it")
        metrics.HUMAN_DECISIONS.labels(approval.action.value).inc()
        with span("invoice.review", **{"ig.invoice_id": invoice_id, "langfuse.session.id": invoice_id,
                                       "ig.action": approval.action.value}):
            self.graph.invoke(Command(resume=approval.model_dump(mode="json")), self._config(invoice_id))
            state = dict(self.graph.get_state(self._config(invoice_id)).values)
            status = InvoiceStatus(state["decision"]["outcome"])
            out = self._persist(invoice_id, state, 0.0, None, status)
        return out

    def fail(self, invoice_id: str, exc: BaseException, *, retry_in_s: float | None) -> None:
        """Record a processing failure; requeue it (worker mode) or mark it failed for a human."""
        error = f"{exc.__class__.__name__}: {str(exc)[:300]}"
        if retry_in_s is not None:
            self.repo.requeue(invoice_id, retry_in_s, error)
            self.repo.add_audit(invoice_id, "retry_scheduled", "invoiceguard", {"error": error, "in_s": retry_in_s})
            return
        self.repo.update(invoice_id, status=InvoiceStatus.FAILED, error=error)
        self.repo.add_audit(invoice_id, "failed", "invoiceguard", {"error": error})
        metrics.INVOICES.labels(InvoiceStatus.FAILED.value).inc()
