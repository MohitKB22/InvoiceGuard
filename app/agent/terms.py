"""Turn retrieved clauses into contract terms the rule engine can compare against.

Retrieval decides *which* clauses are in front of us; this module decides what
they say, deterministically. A clause only yields a rate if it literally states
"shall charge <currency> <amount> per <unit> ... (<ITEM-CODE>)", so a distractor
such as "1.25 times the applicable rate" can never be mistaken for a price.
When several rate clauses cover the same item (base rate and an amendment), the
one with the latest effective date on or before the invoice date governs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from app.domain import Clause, RetrievedClause
from app.extraction.normalize import parse_amount

RATE = re.compile(
    r"shall charge\s+(?P<cur>INR|USD|EUR|GBP|Rs\.?)\s*(?P<amt>[\d,]+(?:\.\d{1,2})?)\s+per\s+(?P<unit>[A-Za-z][A-Za-z-]*)"
    r"[^.]*?\((?P<sku>[A-Z]{2,6}(?:-[A-Z0-9]+)+)\)",
    re.I,
)
NET = re.compile(r"\(Net\s+(\d{1,3})\)|\bwithin\s+(\d{1,3})\s+days\b", re.I)


@dataclass(frozen=True)
class RateTerm:
    sku: str
    rate: Decimal
    currency: str
    unit: str
    effective_from: date | None
    clause_id: str


def parse_rate(clause: Clause) -> RateTerm | None:
    m = RATE.search(clause.text)
    if not m:
        return None
    return RateTerm(
        sku=m["sku"].upper(),
        rate=parse_amount(m["amt"]) or Decimal("0"),
        currency="INR" if m["cur"].upper().startswith("RS") else m["cur"].upper(),
        unit=m["unit"].lower(),
        effective_from=clause.effective_date,
        clause_id=clause.clause_id,
    )


def governing_rate(sku: str, on: date | None, retrieved: list[RetrievedClause]) -> RateTerm | None:
    candidates = [t for r in retrieved if (t := parse_rate(r.clause)) and t.sku == sku.upper()]
    if on is not None:
        candidates = [t for t in candidates if t.effective_from is None or t.effective_from <= on]
    if not candidates:
        return None
    return max(candidates, key=lambda t: (t.effective_from or date.min))


def payment_net_days(clause: Clause) -> int | None:
    if "pay" not in clause.text.lower():
        return None
    m = NET.search(clause.text)
    return int(m.group(1) or m.group(2)) if m else None


POLICY_VALIDATORS = {
    "quantity": lambda t: "purchase order" in t and "quantit" in t,
    "duplicate": lambda t: "duplicate" in t,
    "po_required": lambda t: "purchase order" in t and "reference" in t,
}

POLICY_QUERIES = {
    "payment": "payment terms: days after invoice date the buyer pays undisputed invoices (Net days)",
    "quantity": "invoice only quantities authorised on the purchase order; excess quantities need a change order",
    "duplicate": "duplicate invoices: unique invoice number, resubmission of an invoice already submitted",
    "po_required": "each invoice must reference a valid purchase order number",
}


def rate_query(sku: str | None, description: str, unit: str | None) -> str:
    return f"rate the supplier shall charge for {description} ({sku or ''}) per {unit or 'unit'}"


def first_matching(kind: str, retrieved: list[RetrievedClause]) -> Clause | None:
    for r in retrieved:
        text = r.clause.text.lower()
        if kind == "payment":
            if payment_net_days(r.clause) is not None:
                return r.clause
        elif POLICY_VALIDATORS[kind](text):
            return r.clause
    return None
