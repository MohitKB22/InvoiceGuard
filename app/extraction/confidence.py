"""Model-agnostic extraction confidence.

Token log-probabilities are not comparable across a template parser, a vLLM
model and the Claude API, so confidence comes from checks every extractor can
be held to:

* required fields present
* each line's quantity x unit price equals its amount
* lines sum to the subtotal, and subtotal + tax equals the total
* dates parse and are plausible
* provenance: identifiers and the total actually appear in the document text
  (a cheap guard against a model inventing a plausible PO number)
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from decimal import Decimal

from app.domain import InvoiceExtraction
from app.extraction.normalize import money_variants

WEIGHTS = {"required": 0.30, "line_math": 0.20, "totals_math": 0.20, "dates": 0.10, "provenance": 0.20}
TOL = Decimal("0.02")


def _close(a: Decimal | None, b: Decimal | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= TOL


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def score(inv: InvoiceExtraction, source_text: str | None = None) -> tuple[float, dict[str, float]]:
    required = [
        bool(inv.invoice_number),
        bool(inv.vendor_name or inv.vendor_tax_id),
        inv.invoice_date is not None,
        bool(inv.po_number),
        inv.total is not None,
        len(inv.lines) > 0,
    ]
    parts: dict[str, float] = {"required": sum(required) / len(required)}

    if inv.lines:
        ok = sum(_close((ln.quantity * ln.unit_price).quantize(Decimal("0.01")), ln.amount) for ln in inv.lines)
        parts["line_math"] = ok / len(inv.lines)
    else:
        parts["line_math"] = 0.0

    line_sum = sum((ln.amount for ln in inv.lines), Decimal("0")) if inv.lines else None
    sub_ok = _close(line_sum, inv.subtotal)
    tot_ok = inv.subtotal is not None and _close(inv.subtotal + (inv.tax or Decimal("0")), inv.total)
    parts["totals_math"] = (sub_ok + tot_ok) / 2

    today = date.today()
    d_ok = inv.invoice_date is not None and date(2000, 1, 1) <= inv.invoice_date <= today + timedelta(days=366)
    due_ok = inv.due_date is None or (inv.invoice_date is not None and inv.due_date >= inv.invoice_date)
    parts["dates"] = (d_ok + due_ok) / 2

    if source_text is None:
        parts["provenance"] = 1.0
    else:
        hay = _squash(source_text)
        checks = [
            _squash(v) in hay
            for v in (inv.invoice_number, inv.po_number, inv.vendor_tax_id)
            if v
        ]
        if inv.total is not None:
            checks.append(any(_squash(v) in hay for v in money_variants(inv.total)))
        parts["provenance"] = sum(checks) / len(checks) if checks else 0.0

    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return round(total, 4), {k: round(v, 3) for k, v in parts.items()}
