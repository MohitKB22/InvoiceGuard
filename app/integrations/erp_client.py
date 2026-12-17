"""ERP access, split into a reader and a writer on purpose.

The agent's tools are built on ``ReadOnlyERP``, which wraps a reader and has no
write methods at all (no ``__getattr__`` pass-through), so nothing reachable
from a model can post, hold or pay. The writer is used in exactly one place,
``app/agent/actions.py``, and every call must carry an ``ApprovalBasis``.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any, Protocol

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.domain import ApprovalBasis, InvoiceExtraction, PostedInvoice, PurchaseOrder, Vendor
from erp_mock.store import ERPConflict, ERPStore

log = logging.getLogger(__name__)


class ERPUnavailable(RuntimeError):
    pass


class ERPDuplicate(RuntimeError):
    pass


class ERPReader(Protocol):
    def get_vendor(self, vendor_id: str) -> Vendor | None: ...
    def find_vendor(self, tax_id: str | None, name: str | None) -> Vendor | None: ...
    def list_vendors(self) -> list[Vendor]: ...
    def get_po(self, po_number: str) -> PurchaseOrder | None: ...
    def list_posted_invoices(self, vendor_id: str, invoice_number: str | None = None) -> list[PostedInvoice]: ...
    def ping(self) -> bool: ...


class ERPWriter(Protocol):
    def post_invoice(self, inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> PostedInvoice: ...
    def hold_invoice(self, inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> PostedInvoice: ...


def _payload(inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> dict[str, Any]:
    return {
        "vendor_id": vendor_id,
        "invoice_number": inv.invoice_number,
        "po_number": inv.po_number,
        "invoice_date": inv.invoice_date.isoformat() if inv.invoice_date else None,
        "total": str(inv.total or Decimal("0")),
        "lines": [{"sku": ln.sku, "quantity": str(ln.quantity)} for ln in inv.lines],
        "approval_basis": basis.model_dump(),
    }


class InProcessERP:
    """Talks to an ``ERPStore`` directly. Used in tests, evals and single-process demos."""

    def __init__(self, store: ERPStore) -> None:
        self.store = store

    def get_vendor(self, vendor_id: str) -> Vendor | None:
        v = self.store.get_vendor(vendor_id)
        return Vendor.model_validate(v) if v else None

    def find_vendor(self, tax_id: str | None, name: str | None) -> Vendor | None:
        v = self.store.find_vendor(tax_id=tax_id, name=name)
        return Vendor.model_validate(v) if v else None

    def list_vendors(self) -> list[Vendor]:
        return [Vendor.model_validate(v) for v in self.store.list_vendors()]

    def get_po(self, po_number: str) -> PurchaseOrder | None:
        po = self.store.get_po(po_number)
        return PurchaseOrder.model_validate(po) if po else None

    def list_posted_invoices(self, vendor_id: str, invoice_number: str | None = None) -> list[PostedInvoice]:
        return [PostedInvoice.model_validate(r) for r in self.store.list_posted_invoices(vendor_id, invoice_number)]

    def ping(self) -> bool:
        return True

    def post_invoice(self, inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> PostedInvoice:
        try:
            return PostedInvoice.model_validate(self.store.post_invoice(_payload(inv, vendor_id, basis)))
        except ERPConflict as exc:
            raise ERPDuplicate(str(exc)) from exc

    def hold_invoice(self, inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> PostedInvoice:
        try:
            return PostedInvoice.model_validate(self.store.hold_invoice(_payload(inv, vendor_id, basis)))
        except ERPConflict as exc:
            raise ERPDuplicate(str(exc)) from exc


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (502, 503, 504)


_retry = retry(
    retry=retry_if_exception(_retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=0.2, max=3),
    reraise=True,
)


class HttpERP:
    """Client for the ERP mock's HTTP API (or a real adapter exposing the same contract)."""

    def __init__(self, base_url: str, timeout_s: float = 5.0, api_key: str | None = None) -> None:
        headers = {"X-ERP-Key": api_key} if api_key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, headers=headers)

    @_retry
    def _get(self, path: str, **params: Any) -> Any:
        r = self._http.get(path, params={k: v for k, v in params.items() if v is not None})
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    @_retry
    def _post(self, path: str, body: dict[str, Any]) -> Any:
        r = self._http.post(path, json=body)
        if r.status_code == 409:
            raise ERPDuplicate(r.json().get("detail", "duplicate"))
        r.raise_for_status()
        return r.json()

    def _call(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            raise ERPUnavailable(f"ERP call failed: {exc.__class__.__name__}") from exc

    def get_vendor(self, vendor_id: str) -> Vendor | None:
        v = self._call(self._get, f"/vendors/{vendor_id}")
        return Vendor.model_validate(v) if v else None

    def find_vendor(self, tax_id: str | None, name: str | None) -> Vendor | None:
        rows = self._call(self._get, "/vendors", tax_id=tax_id, name=name) or []
        return Vendor.model_validate(rows[0]) if rows else None

    def list_vendors(self) -> list[Vendor]:
        return [Vendor.model_validate(v) for v in self._call(self._get, "/vendors") or []]

    def get_po(self, po_number: str) -> PurchaseOrder | None:
        po = self._call(self._get, f"/purchase-orders/{po_number}")
        return PurchaseOrder.model_validate(po) if po else None

    def list_posted_invoices(self, vendor_id: str, invoice_number: str | None = None) -> list[PostedInvoice]:
        rows = self._call(self._get, "/invoices", vendor_id=vendor_id, invoice_number=invoice_number) or []
        return [PostedInvoice.model_validate(r) for r in rows]

    def ping(self) -> bool:
        try:
            return self._http.get("/health", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def post_invoice(self, inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> PostedInvoice:
        return PostedInvoice.model_validate(self._call(self._post, "/invoices", _payload(inv, vendor_id, basis)))

    def hold_invoice(self, inv: InvoiceExtraction, vendor_id: str, basis: ApprovalBasis) -> PostedInvoice:
        return PostedInvoice.model_validate(self._call(self._post, "/invoices/hold", _payload(inv, vendor_id, basis)))


class ReadOnlyERP:
    """The only ERP surface the agent's tools can see."""

    __slots__ = ("_reader",)

    def __init__(self, reader: ERPReader) -> None:
        self._reader = reader

    def get_vendor(self, vendor_id: str) -> Vendor | None:
        return self._reader.get_vendor(vendor_id)

    def find_vendor(self, tax_id: str | None, name: str | None) -> Vendor | None:
        return self._reader.find_vendor(tax_id, name)

    def list_vendors(self) -> list[Vendor]:
        return self._reader.list_vendors()

    def get_po(self, po_number: str) -> PurchaseOrder | None:
        return self._reader.get_po(po_number)

    def list_posted_invoices(self, vendor_id: str, invoice_number: str | None = None) -> list[PostedInvoice]:
        return self._reader.list_posted_invoices(vendor_id, invoice_number)
