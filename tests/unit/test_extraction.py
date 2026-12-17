from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from app.domain import InvoiceExtraction, LineItem
from app.extraction.confidence import score
from app.extraction.llm_extractor import to_extraction
from app.extraction.normalize import fmt_inr, parse_amount, parse_date, parse_net_days
from app.extraction.pdf import PDFError, pdf_to_text
from app.extraction.router import ExtractionRouter
from app.extraction.rules_extractor import RulesExtractor
from tests.conftest import pdf_text


@pytest.mark.parametrize("raw,expected", [
    ("1,20,000.00", Decimal("120000.00")), ("INR 4,500.00", Decimal("4500.00")), ("3634.40", Decimal("3634.40")),
    ("₹ 99", Decimal("99")), (None, None), ("n/a", None),
])
def test_parse_amount(raw, expected):  # type: ignore[no-untyped-def]
    assert parse_amount(raw) == expected


@pytest.mark.parametrize("raw", ["2026-03-14", "14/03/2026", "14 Mar 2026", "14th March 2026", "March 14, 2026"])
def test_parse_date_formats(raw):  # type: ignore[no-untyped-def]
    assert parse_date(raw) == date(2026, 3, 14)


def test_net_days_and_inr_format():
    assert parse_net_days("Net 45") == 45
    assert parse_net_days("payable within 30 days") == 30
    assert parse_net_days(None) is None
    assert fmt_inr(Decimal("120000")) == "1,20,000.00"
    assert fmt_inr(Decimal("4500.5")) == "4,500.50"


def _fields_match(inv: InvoiceExtraction, expected: dict) -> list[str]:
    got = inv.model_dump(mode="json")
    bad = [k for k in expected if k != "lines" and str(got.get(k)) != str(expected[k])]
    for g, e in zip(got["lines"], expected["lines"]):
        for k in ("sku", "quantity", "unit_price", "amount"):
            if k == "sku" and g[k] != e[k] or k != "sku" and Decimal(g[k]) != Decimal(e[k]):
                bad.append(f"line{e['line_no']}.{k}")
    if len(got["lines"]) != len(expected["lines"]):
        bad.append("line_count")
    return bad


def test_rules_extractor_exact_on_template_layouts(golden):  # type: ignore[no-untyped-def]
    ex = RulesExtractor()
    for row in golden:
        if row["layout"] == "freeform":
            continue
        text = pdf_text(row)
        inv = ex.extract(text)
        assert _fields_match(inv, row["fields"]) == [], row["id"]
        conf, _ = score(inv, text)
        assert conf >= 0.95, row["id"]


def test_freeform_layout_defeats_template_parser(golden):  # type: ignore[no-untyped-def]
    row = next(r for r in golden if r["layout"] == "freeform")
    text = pdf_text(row)
    conf, parts = score(RulesExtractor().extract(text), text)
    assert conf < 0.85 and parts["line_math"] == 0.0


def test_provenance_penalises_invented_identifiers(golden):  # type: ignore[no-untyped-def]
    row = next(r for r in golden if r["layout"] == "classic")
    text = pdf_text(row)
    inv = RulesExtractor().extract(text)
    honest, _ = score(inv, text)
    invented, parts = score(inv.model_copy(update={"po_number": "PO-2026-7777", "invoice_number": "FAKE-1"}), text)
    assert invented < honest and parts["provenance"] < 1.0


def test_llm_payload_parses_strings_to_decimals():
    inv = to_extraction({
        "invoice_number": "X-1", "invoice_date": "2026-03-14", "total": "1,180.00", "subtotal": "1000.00", "tax": "180",
        "lines": [{"line_no": 1, "sku": "A-1", "quantity": "2", "unit_price": "500.00", "amount": "1000.00"},
                  {"line_no": 2, "sku": "B-1", "quantity": "oops", "unit_price": "1", "amount": "1"}],
    })
    assert inv.total == Decimal("1180.00") and len(inv.lines) == 1 and inv.invoice_date == date(2026, 3, 14)


class _Fake:
    uses_model_text = True

    def __init__(self, name, inv=None, exc=None):  # type: ignore[no-untyped-def]
        self.name, self._inv, self._exc = name, inv, exc
        self.seen: list[str] = []

    def extract(self, text):  # type: ignore[no-untyped-def]
        self.seen.append(text)
        if self._exc:
            raise self._exc
        return self._inv


GOOD = InvoiceExtraction(invoice_number="INV-1", vendor_name="V", po_number="PO-1", invoice_date=date(2026, 3, 1),
                         lines=[LineItem(line_no=1, sku="A-1", quantity=Decimal(2), unit_price=Decimal(10), amount=Decimal(20))],
                         subtotal=Decimal(20), tax=Decimal("3.60"), total=Decimal("23.60"))


def test_router_falls_back_and_records_attempts():
    failing = _Fake("vllm", exc=TimeoutError())
    weak = _Fake("anthropic", inv=InvoiceExtraction(invoice_number="INV-1"))
    good = _Fake("rules", inv=GOOD)
    good.uses_model_text = False
    res = ExtractionRouter([failing, weak, good], 0.85).extract("INV-1 PO-1 23.60", "redacted text")
    assert res.extractor == "rules" and not res.low_confidence
    assert [a.extractor for a in res.attempts] == ["vllm", "anthropic", "rules"]
    assert failing.seen == ["redacted text"] and good.seen == ["INV-1 PO-1 23.60"]


def test_router_marks_low_confidence_when_nothing_clears():
    res = ExtractionRouter([_Fake("rules", inv=InvoiceExtraction(invoice_number="INV-1"))], 0.85).extract("x", "x")
    assert res.low_confidence and res.extractor == "rules"


def test_pdf_guard():
    with pytest.raises(PDFError):
        pdf_to_text(b"not a pdf")
