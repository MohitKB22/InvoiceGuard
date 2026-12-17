"""The agent's tool allow-list. Every tool reads; none writes.

A model can ask for contract clauses, a purchase order, the vendor record or
earlier invoices. It cannot approve, post, hold or pay, because no such tool
exists and the ERP object behind these tools (``ReadOnlyERP``) has no write
methods. The registry refuses any name outside the allow-list, counts the
refusal, and refuses at start-up to register a tool whose name looks like a
write (a guard against a future edit quietly adding one).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from app.integrations.erp_client import ReadOnlyERP
from app.observability import metrics
from app.retrieval.hybrid import HybridRetriever

ALLOWED_TOOLS = frozenset({"search_contract_clauses", "get_purchase_order", "get_vendor", "find_prior_invoices"})
WRITE_LIKE = re.compile(r"(?:^|_)(?:pay|payment|approve|post|write|update|delete|hold|transfer|send|clear|release|set)(?:_|$)", re.I)


class ToolDenied(PermissionError):
    pass


SPECS: dict[str, dict[str, Any]] = {
    "search_contract_clauses": {
        "description": "Search this vendor's contract. Returns clause ids, headings and text.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    "get_purchase_order": {
        "description": "Fetch a purchase order with its lines and quantities already invoiced.",
        "input_schema": {"type": "object", "properties": {"po_number": {"type": "string"}}, "required": ["po_number"]},
    },
    "get_vendor": {
        "description": "Fetch the vendor master record for this invoice's vendor.",
        "input_schema": {"type": "object", "properties": {}},
    },
    "find_prior_invoices": {
        "description": "List invoices from this vendor already held by the ERP.",
        "input_schema": {"type": "object", "properties": {"invoice_number": {"type": "string"}}},
    },
}


class ToolRegistry:
    def __init__(self, *, erp: ReadOnlyERP, retriever: HybridRetriever, contract_id: str | None, vendor_id: str | None) -> None:
        if not isinstance(erp, ReadOnlyERP):
            raise TypeError("tools must be built on ReadOnlyERP")
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "search_contract_clauses": lambda a: [
                {"clause_id": r.clause.clause_id, "heading": r.clause.heading, "text": r.clause.text}
                for r in (retriever.search(contract_id, str(a.get("query", ""))[:300]) if contract_id else [])
            ],
            "get_purchase_order": lambda a: (po.model_dump(mode="json") if (po := erp.get_po(str(a.get("po_number", "")))) and
                                             po.vendor_id == vendor_id else {"error": "not found for this vendor"}),
            "get_vendor": lambda a: (v.model_dump(mode="json") if vendor_id and (v := erp.get_vendor(vendor_id)) else None),
            "find_prior_invoices": lambda a: [p.model_dump(mode="json") for p in
                                              erp.list_posted_invoices(vendor_id, a.get("invoice_number"))] if vendor_id else [],
        }
        for name in self._handlers:
            if name not in ALLOWED_TOOLS or WRITE_LIKE.search(name):
                raise RuntimeError(f"tool {name!r} is not on the read-only allow-list")

    def specs(self) -> list[dict[str, Any]]:
        return [{"name": n, **SPECS[n]} for n in sorted(self._handlers)]

    def call(self, name: str, args: dict[str, Any]) -> Any:
        if name not in ALLOWED_TOOLS or name not in self._handlers:
            metrics.TOOL_CALLS.labels(name[:40], "false").inc()
            raise ToolDenied(f"tool {name!r} is not allowed")
        metrics.TOOL_CALLS.labels(name, "true").inc()
        return self._handlers[name](args or {})
