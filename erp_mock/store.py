"""In-memory ERP state seeded from JSON.

The store is used two ways: behind the mock's HTTP API (``erp_mock.main``) and
in-process by the eval harness and tests, so both exercise the same rules.

It enforces the one invariant the whole system is built around: an invoice can
only be posted for the payment run with an approval basis of ``rule_check`` or
``human``. There is no payment endpoint at all; paying is the ERP's own payment
run, outside this system.
"""

from __future__ import annotations

import copy
import json
import threading
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


class ERPError(Exception):
    status_code = 400


class ERPNotFound(ERPError):
    status_code = 404


class ERPConflict(ERPError):
    status_code = 409


class ERPValidation(ERPError):
    status_code = 422


ALLOWED_BASIS = {"rule_check", "human"}


class ERPStore:
    def __init__(self, seed: dict[str, Any]) -> None:
        self._lock = threading.RLock()
        self._seed = copy.deepcopy(seed)
        self.reset()

    @classmethod
    def from_file(cls, path: str | Path) -> ERPStore:
        return cls(json.loads(Path(path).read_text()))

    def reset(self) -> None:
        with self._lock:
            seed = copy.deepcopy(self._seed)
            self.buyer = seed.get("buyer", {})
            self.vendors = {v["vendor_id"]: v for v in seed["vendors"]}
            self.pos = {p["po_number"]: p for p in seed["purchase_orders"]}
            self.posted: list[dict[str, Any]] = list(seed.get("posted_invoices", []))
            self._seq = len(self.posted)

    # ------------------------------------------------------------------ reads
    def get_vendor(self, vendor_id: str) -> dict[str, Any] | None:
        with self._lock:
            v = self.vendors.get(vendor_id)
            return copy.deepcopy(v) if v else None

    def list_vendors(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(list(self.vendors.values()))

    def find_vendor(self, tax_id: str | None = None, name: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            if tax_id:
                norm = tax_id.replace(" ", "").upper()
                for v in self.vendors.values():
                    if v["tax_id"].upper() == norm:
                        return copy.deepcopy(v)
            if name:
                best, score = None, 0.0
                for v in self.vendors.values():
                    s = SequenceMatcher(None, v["name"].lower(), name.lower()).ratio()
                    if s > score:
                        best, score = v, s
                if best and score >= 0.85:
                    return copy.deepcopy(best)
            return None

    def get_po(self, po_number: str) -> dict[str, Any] | None:
        with self._lock:
            po = self.pos.get(po_number.strip().upper()) if po_number else None
            return copy.deepcopy(po) if po else None

    def list_posted_invoices(
        self, vendor_id: str, invoice_number: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = [r for r in self.posted if r["vendor_id"] == vendor_id]
            if invoice_number:
                rows = [r for r in rows if r["invoice_number"] == invoice_number]
            return copy.deepcopy(rows)

    # ----------------------------------------------------------------- writes
    def _validate_basis(self, basis: Any) -> dict[str, Any]:
        if not isinstance(basis, dict) or basis.get("kind") not in ALLOWED_BASIS:
            raise ERPValidation("approval_basis.kind must be 'rule_check' or 'human'")
        if not basis.get("reference") or not basis.get("actor"):
            raise ERPValidation("approval_basis needs a reference and an actor")
        return basis

    def post_invoice(self, payload: dict[str, Any], status: str = "posted") -> dict[str, Any]:
        """Enter an invoice for the next payment run (or on hold)."""
        basis = self._validate_basis(payload.get("approval_basis"))
        with self._lock:
            vendor_id = payload["vendor_id"]
            if vendor_id not in self.vendors:
                raise ERPNotFound(f"unknown vendor {vendor_id}")
            number = payload["invoice_number"]
            if any(r["vendor_id"] == vendor_id and r["invoice_number"] == number for r in self.posted):
                raise ERPConflict(f"invoice {number} already exists for {vendor_id}")
            po = self.pos.get(payload.get("po_number") or "")
            if status == "posted" and po is not None:
                by_sku = {ln["sku"]: ln for ln in po["lines"]}
                for line in payload.get("lines", []):
                    pl = by_sku.get(line.get("sku"))
                    if pl is not None:
                        pl["invoiced_quantity"] = str(
                            Decimal(pl["invoiced_quantity"]) + Decimal(str(line["quantity"]))
                        )
            self._seq += 1
            record = {
                "erp_invoice_id": f"ERP-{self._seq:06d}",
                "vendor_id": vendor_id,
                "invoice_number": number,
                "po_number": payload.get("po_number"),
                "invoice_date": payload["invoice_date"],
                "total": str(payload["total"]),
                "status": status,
                "approval_basis": basis,
            }
            self.posted.append(record)
            return copy.deepcopy(record)

    def hold_invoice(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post_invoice(payload, status="on_hold")
