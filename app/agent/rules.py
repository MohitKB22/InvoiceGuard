"""Deterministic checks. These, and only these, decide whether an invoice can clear.

Inputs are the extracted invoice, the ERP context (vendor, PO, earlier
invoices) and the contract terms parsed from retrieved clauses. Every flag
carries the clause it relies on and the evidence a reviewer needs; every check
that ran is recorded with the clauses it consulted, pass or fail, so an
auto-cleared invoice has an audit trail as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from typing import Any

from app.domain import (
    CheckResult,
    Evidence,
    Flag,
    FlagType,
    InvoiceExtraction,
    PurchaseOrder,
    Vendor,
)
from app.extraction.normalize import fmt_inr, parse_net_days

Q = Decimal("0.01")


def money(x: Decimal | None) -> str:
    return f"INR {fmt_inr(x)}" if x is not None else "n/a"


@dataclass
class Terms:
    """Contract terms resolved for one invoice (built by the retrieve_terms node)."""

    rates: dict[int, dict[str, Any] | None] = field(default_factory=dict)  # line_no -> rate term
    net_days: int | None = None
    payment_clause: str | None = None
    quantity_clause: str | None = None
    duplicate_clause: str | None = None
    po_clause: str | None = None
    excerpts: dict[str, str] = field(default_factory=dict)  # clause_id -> text

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> Terms:
        return cls(
            rates={int(k): v for k, v in d.get("rates", {}).items()},
            net_days=d.get("net_days"),
            payment_clause=d.get("payment_clause"),
            quantity_clause=d.get("quantity_clause"),
            duplicate_clause=d.get("duplicate_clause"),
            po_clause=d.get("po_clause"),
            excerpts=d.get("excerpts", {}),
        )


@dataclass
class RuleReport:
    flags: list[Flag]
    checks: list[CheckResult]


class RuleEngine:
    def __init__(self, money_tolerance: float = 0.01, auto_clear_max_total: float | None = None) -> None:
        self.tol = Decimal(str(money_tolerance))
        self.max_total = Decimal(str(auto_clear_max_total)) if auto_clear_max_total else None

    def _excerpt(self, terms: Terms, clause_id: str | None) -> list[Evidence]:
        if clause_id and clause_id in terms.excerpts:
            return [Evidence(source="contract", ref=clause_id, excerpt=terms.excerpts[clause_id][:400])]
        return []

    def run(
        self,
        inv: InvoiceExtraction,
        *,
        vendor: Vendor | None,
        po: PurchaseOrder | None,
        terms: Terms,
        prior: list[dict[str, Any]],
        low_confidence: bool,
    ) -> RuleReport:
        flags: list[Flag] = []
        checks: list[CheckResult] = []

        # --- arithmetic (only meaningful when extraction itself is trusted) ------
        if not low_confidence and inv.lines:
            bad = [ln.line_no for ln in inv.lines if abs(ln.quantity * ln.unit_price - ln.amount) > self.tol]
            line_sum = sum((ln.amount for ln in inv.lines), Decimal("0"))
            sub_bad = inv.subtotal is not None and abs(line_sum - inv.subtotal) > self.tol
            tot_bad = (inv.subtotal is not None and inv.total is not None
                       and abs(inv.subtotal + (inv.tax or 0) - inv.total) > self.tol)
            ok = not (bad or sub_bad or tot_bad)
            checks.append(CheckResult(name="arithmetic", passed=ok, detail="" if ok else f"lines {bad}"))
            if not ok:
                flags.append(Flag(type=FlagType.MATH_MISMATCH, severity="medium",
                                  message="Invoice arithmetic does not add up (line amounts, subtotal or total).",
                                  evidence=[Evidence(source="invoice", ref="totals",
                                                     excerpt=f"lines sum {money(line_sum)}, subtotal {money(inv.subtotal)}, total {money(inv.total)}")]))

        # --- vendor ----------------------------------------------------------------
        if vendor is None:
            checks.append(CheckResult(name="vendor_known", passed=False))
            flags.append(Flag(type=FlagType.UNKNOWN_VENDOR, severity="high",
                              message=f"Vendor '{inv.vendor_name}' (tax id {inv.vendor_tax_id}) is not in the vendor master.",
                              evidence=[Evidence(source="erp", ref="vendor_master", excerpt="no match on GSTIN or name")]))
            return RuleReport(flags, checks)
        checks.append(CheckResult(name="vendor_known", passed=True, detail=vendor.vendor_id))

        # --- purchase order ----------------------------------------------------------
        po_ok = po is not None and po.vendor_id == vendor.vendor_id and po.status == "open"
        checks.append(CheckResult(name="po_valid", passed=po_ok, clause_ids=[c for c in [terms.po_clause] if c]))
        if not po_ok:
            why = ("no purchase order number on the invoice" if not inv.po_number
                   else f"PO {inv.po_number} not found" if po is None
                   else f"PO {inv.po_number} belongs to {po.vendor_id}" if po.vendor_id != vendor.vendor_id
                   else f"PO {inv.po_number} is {po.status}")
            flags.append(Flag(type=FlagType.PO_NOT_FOUND, severity="high", message=f"Invoice cannot be matched: {why}.",
                              clause_id=terms.po_clause, amount_at_risk=inv.total,
                              evidence=[Evidence(source="erp", ref=inv.po_number or "-", excerpt=why),
                                        *self._excerpt(terms, terms.po_clause)]))

        # --- rates -------------------------------------------------------------------
        for ln in inv.lines:
            rt = terms.rates.get(ln.line_no)
            if not rt:
                checks.append(CheckResult(name=f"rate_line_{ln.line_no}", passed=False, detail="no rate clause found"))
                flags.append(Flag(type=FlagType.RATE_NOT_FOUND, severity="medium", line_no=ln.line_no,
                                  message=f"No contract rate found for line {ln.line_no} ({ln.sku or ln.description}).",
                                  actual=money(ln.unit_price),
                                  evidence=[Evidence(source="invoice", ref=f"line {ln.line_no}", excerpt=ln.description)]))
                continue
            rate = Decimal(rt["rate"])
            passed = ln.unit_price <= rate + self.tol
            checks.append(CheckResult(name=f"rate_line_{ln.line_no}", passed=passed, clause_ids=[rt["clause_id"]],
                                      detail=f"{money(ln.unit_price)} vs contract {money(rate)}"))
            if not passed:
                at_risk = ((ln.unit_price - rate) * ln.quantity).quantize(Q)
                flags.append(Flag(
                    type=FlagType.OVER_RATE, severity="high", line_no=ln.line_no, clause_id=rt["clause_id"],
                    message=(f"Line {ln.line_no} ({ln.sku}) is billed at {money(ln.unit_price)} per {rt['unit']}; "
                             f"the contract rate is {money(rate)}."),
                    expected=f"{money(rate)} per {rt['unit']}", actual=f"{money(ln.unit_price)} per {ln.unit or rt['unit']}",
                    amount_at_risk=at_risk,
                    evidence=[*self._excerpt(terms, rt["clause_id"]),
                              Evidence(source="invoice", ref=f"line {ln.line_no}",
                                       excerpt=f"{ln.sku} {ln.description}: {ln.quantity} x {money(ln.unit_price)} = {money(ln.amount)}")],
                ))

        # --- quantities against the PO --------------------------------------------------
        if po_ok and po is not None:
            by_sku = {pl.sku: pl for pl in po.lines}
            for ln in inv.lines:
                pl = by_sku.get(ln.sku or "")
                if pl is None:
                    passed, detail = False, f"{ln.sku} is not on {po.po_number}"
                    expected, at_risk = "item on the purchase order", ln.amount
                else:
                    passed = ln.quantity <= pl.remaining
                    detail = f"invoiced {ln.quantity}, remaining on PO {pl.remaining} of {pl.quantity}"
                    expected = f"at most {pl.remaining} {pl.unit}"
                    at_risk = ((ln.quantity - pl.remaining) * ln.unit_price).quantize(Q) if not passed else None
                checks.append(CheckResult(name=f"quantity_line_{ln.line_no}", passed=passed,
                                          clause_ids=[c for c in [terms.quantity_clause] if c], detail=detail))
                if not passed:
                    flags.append(Flag(
                        type=FlagType.QUANTITY_MISMATCH, severity="high", line_no=ln.line_no,
                        clause_id=terms.quantity_clause, message=f"Line {ln.line_no}: {detail}.",
                        expected=expected, actual=f"{ln.quantity} {ln.unit or ''}".strip(), amount_at_risk=at_risk,
                        evidence=[Evidence(source="purchase_order", ref=po.po_number, excerpt=detail),
                                  *self._excerpt(terms, terms.quantity_clause)],
                    ))

        # --- payment terms --------------------------------------------------------------
        if terms.net_days is None:
            checks.append(CheckResult(name="payment_terms", passed=False, detail="payment clause not found"))
            flags.append(Flag(type=FlagType.POLICY_REVIEW, severity="low", origin="policy",
                              message="Could not verify payment terms: no payment clause was retrieved."))
        else:
            stated = parse_net_days(inv.payment_terms)
            problems = []
            if stated is not None and stated != terms.net_days:
                problems.append(f"invoice states Net {stated}")
            if inv.invoice_date and inv.due_date and inv.due_date < inv.invoice_date + timedelta(days=terms.net_days):
                problems.append(f"due date {inv.due_date.isoformat()} is earlier than "
                                f"{(inv.invoice_date + timedelta(days=terms.net_days)).isoformat()}")
            passed = not problems
            checks.append(CheckResult(name="payment_terms", passed=passed, clause_ids=[terms.payment_clause or ""],
                                      detail="; ".join(problems) or f"Net {terms.net_days}"))
            if not passed:
                flags.append(Flag(
                    type=FlagType.WRONG_TERMS, severity="medium", clause_id=terms.payment_clause,
                    message=f"Payment terms conflict with the contract (Net {terms.net_days}): {'; '.join(problems)}.",
                    expected=f"Net {terms.net_days}", actual=inv.payment_terms or (inv.due_date.isoformat() if inv.due_date else "?"),
                    evidence=self._excerpt(terms, terms.payment_clause),
                ))

        # --- duplicates -----------------------------------------------------------------
        checks.append(CheckResult(name="duplicate", passed=not prior,
                                  clause_ids=[c for c in [terms.duplicate_clause] if c],
                                  detail=f"{len(prior)} earlier match(es)"))
        if prior:
            ev = [Evidence(source=p["source"], ref=p["ref"], excerpt=p["why"]) for p in prior[:5]]
            flags.append(Flag(
                type=FlagType.DUPLICATE, severity="high", clause_id=terms.duplicate_clause, amount_at_risk=inv.total,
                message=f"Possible duplicate: {prior[0]['why']}.",
                evidence=[*ev, *self._excerpt(terms, terms.duplicate_clause)],
            ))

        # --- policy: value limit for unattended clearing --------------------------------
        if self.max_total is not None and inv.total is not None and inv.total > self.max_total:
            flags.append(Flag(type=FlagType.POLICY_REVIEW, severity="low", origin="policy",
                              message=f"Total {money(inv.total)} is above the auto-clear limit {money(self.max_total)}."))
        return RuleReport(flags, checks)
