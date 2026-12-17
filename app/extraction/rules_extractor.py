"""Template parser for the invoice layouts this customer already receives.

Zero cost and sub-millisecond, but brittle by design: it knows labelled header
fields and one-row-per-line tables. A letter-style invoice defeats it, its
confidence drops, and the router escalates to a model (or to a human).
"""

from __future__ import annotations

import re

from app.domain import InvoiceExtraction, LineItem
from app.extraction.normalize import parse_amount, parse_date

_F = re.I | re.M
INVOICE_NO = re.compile(r"^\s*(?:invoice\s*(?:no\.?|number|#)|inv\.?\s*no\.?)\s*[:#]?\s*([A-Z0-9][\w/.-]*)", _F)
INVOICE_DATE = re.compile(r"^\s*(?:invoice\s*date|date\s*of\s*issue|bill\s*date)\s*:?\s*(.+?)\s*$", _F)
PO_NUMBER = re.compile(
    r"^\s*(?:p\.?o\.?\s*(?:number|no\.?|#)?|purchase\s*order(?:\s*(?:no\.?|number|#))?)\s*[:#]?\s*([A-Z0-9][A-Z0-9/-]{3,})", _F
)
PO_ANYWHERE = re.compile(r"\bPO-\d{4}-\d{3,5}\b")
TERMS = re.compile(r"^\s*(?:payment\s*terms|terms)\s*:?\s*(.+?)\s*$", _F)
DUE_DATE = re.compile(r"^\s*(?:due\s*date|payment\s*due|pay\s*by)\s*:?\s*(.+?)\s*$", _F)
TAX_ID = re.compile(r"^\s*(?:GSTIN|Tax\s*ID|GST\s*No\.?)\s*:?\s*(\d{2}[A-Z0-9]{13})", _F)
SUBTOTAL = re.compile(r"^\s*(?:sub\s*-?\s*total|net\s*amount|taxable\s*value)\b[^\n\d]*([\d,]+\.\d{2})\s*$", _F)
TAX = re.compile(r"^\s*(?:[CSI]?GST|tax)\b[^\n\d]*(?:\d+(?:\.\d+)?\s*%)?[^\n\d]*([\d,]+\.\d{2})\s*$", _F)
TOTAL = re.compile(r"^\s*(?:total\s*due|amount\s*payable|grand\s*total|invoice\s*total|total)\b[^\n\d]*([\d,]+\.\d{2})\s*$", _F)
LINE = re.compile(
    r"^(?P<sku>[A-Z]{2,6}(?:-[A-Z0-9]+)+)\s+(?P<desc>.+?)\s+(?P<qty>\d[\d,]*(?:\.\d+)?)\s+"
    r"(?P<unit>[A-Za-z][A-Za-z-]*)\s+(?P<price>[\d,]+\.\d{2})\s+(?P<amount>[\d,]+\.\d{2})\s*$",
    re.M,
)
_SKIP_FIRST = {"invoice", "tax invoice", "proforma invoice", "bill"}


def _first(pattern: re.Pattern[str], text: str) -> str | None:
    m = pattern.search(text)
    return m.group(1).strip() if m else None


class RulesExtractor:
    name = "rules"
    uses_model_text = False

    def extract(self, text: str) -> InvoiceExtraction:
        lines_out = []
        for i, m in enumerate(LINE.finditer(text), start=1):
            lines_out.append(
                LineItem(
                    line_no=i,
                    sku=m["sku"],
                    description=m["desc"].strip(),
                    quantity=parse_amount(m["qty"]),
                    unit=m["unit"],
                    unit_price=parse_amount(m["price"]),
                    amount=parse_amount(m["amount"]),
                )
            )
        vendor_name = next(
            (ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip().lower() not in _SKIP_FIRST),
            None,
        )
        po = _first(PO_NUMBER, text)
        if not po:
            m = PO_ANYWHERE.search(text)
            po = m.group(0) if m else None
        currency = "INR" if re.search(r"\bINR\b|₹|\bRs\.?", text) else None
        return InvoiceExtraction(
            invoice_number=_first(INVOICE_NO, text),
            vendor_name=vendor_name,
            vendor_tax_id=_first(TAX_ID, text),
            po_number=po,
            invoice_date=parse_date(_first(INVOICE_DATE, text)),
            due_date=parse_date(_first(DUE_DATE, text)),
            payment_terms=_first(TERMS, text),
            currency=currency,
            lines=lines_out,
            subtotal=parse_amount(_first(SUBTOTAL, text)),
            tax=parse_amount(_first(TAX, text)),
            total=parse_amount(_first(TOTAL, text)),
        )
