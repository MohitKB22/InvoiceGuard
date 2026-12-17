from __future__ import annotations

from datetime import date
from decimal import Decimal

from app.agent.rules import RuleEngine, Terms
from app.domain import FlagType, InvoiceExtraction, LineItem, POLine, PurchaseOrder, Vendor

V = Vendor(vendor_id="V1", name="Acme", tax_id="27AAKFA4821M1ZQ", contract_id="C")
PO = PurchaseOrder(po_number="PO-1", vendor_id="V1", contract_id="C", issued_on=date(2026, 1, 5), lines=[
    POLine(line_no=1, sku="CONS-SR", description="Senior", quantity=Decimal(100), unit="hour",
           unit_price=Decimal(4500), invoiced_quantity=Decimal(60)),
])
TERMS = Terms(rates={1: {"rate": "4500.00", "unit": "hour", "clause_id": "C#3.1"}}, net_days=45,
              payment_clause="C#4.1", quantity_clause="C#5.1", duplicate_clause="C#6.2", po_clause="C#6.1",
              excerpts={"C#3.1": "rate text", "C#4.1": "Net 45", "C#5.1": "po text", "C#6.2": "dup text"})


def inv(qty="10", price="4500.00", terms="Net 45", due=date(2026, 4, 15), po="PO-1", sku="CONS-SR") -> InvoiceExtraction:  # type: ignore[no-untyped-def]
    q, p = Decimal(qty), Decimal(price)
    amt = q * p
    return InvoiceExtraction(invoice_number="A-1", vendor_name="Acme", po_number=po, invoice_date=date(2026, 3, 1),
                             due_date=due, payment_terms=terms, currency="INR",
                             lines=[LineItem(line_no=1, sku=sku, description="Senior", quantity=q, unit="hour",
                                             unit_price=p, amount=amt)],
                             subtotal=amt, tax=(amt * Decimal("0.18")).quantize(Decimal("0.01")),
                             total=amt + (amt * Decimal("0.18")).quantize(Decimal("0.01")))


def run(i, **kw):  # type: ignore[no-untyped-def]
    args = {"vendor": V, "po": PO, "terms": TERMS, "prior": [], "low_confidence": False, **kw}
    return RuleEngine(0.01, 1_000_000).run(i, **args)


def types(report):  # type: ignore[no-untyped-def]
    return sorted(f.type.value for f in report.flags)


def test_clean_invoice_passes_with_cited_checks():
    r = run(inv())
    assert r.flags == []
    assert any(c.name == "rate_line_1" and c.clause_ids == ["C#3.1"] for c in r.checks)


def test_over_rate_flag_cites_rate_clause_and_amount():
    r = run(inv(price="4860.00"))
    f = r.flags[0]
    assert f.type == FlagType.OVER_RATE and f.clause_id == "C#3.1" and f.amount_at_risk == Decimal("3600.00")


def test_rounding_within_tolerance_passes():
    assert run(inv(price="4500.01")).flags == []


def test_quantity_over_remaining_po_balance():
    f = run(inv(qty="45")).flags[0]
    assert f.type == FlagType.QUANTITY_MISMATCH and f.clause_id == "C#5.1" and "remaining on PO 40" in f.message


def test_item_not_on_po():
    r = run(inv(sku="ARCH-LD"), terms=Terms(**{**TERMS.__dict__, "rates": {1: {"rate": "6500", "unit": "hour", "clause_id": "C#3.3"}}}))
    assert FlagType.QUANTITY_MISMATCH in {f.type for f in r.flags}


def test_wrong_terms_by_label_and_by_due_date():
    assert types(run(inv(terms="Net 15", due=date(2026, 3, 16)))) == ["wrong_terms"]
    assert types(run(inv(due=date(2026, 3, 20)))) == ["wrong_terms"]


def test_duplicate_from_prior_receipt():
    r = run(inv(), prior=[{"source": "erp", "ref": "ERP-1", "why": "invoice number A-1 already in the ERP (paid)"}])
    assert types(r) == ["duplicate"] and r.flags[0].clause_id == "C#6.2"


def test_unknown_vendor_stops_contract_checks():
    assert types(run(inv(), vendor=None)) == ["unknown_vendor"]


def test_po_not_found_and_missing_rate():
    assert "po_not_found" in types(run(inv(po="PO-404"), po=None))
    assert types(run(inv(), terms=Terms(**{**TERMS.__dict__, "rates": {1: None}}))) == ["rate_not_found"]


def test_amount_above_auto_clear_limit_needs_review():
    assert types(run(inv(qty="40", price="4500.00"))) == []
    big = RuleEngine(0.01, 100_000).run(inv(qty="40"), vendor=V, po=PO, terms=TERMS, prior=[], low_confidence=False)
    assert [f.type for f in big.flags] == [FlagType.POLICY_REVIEW]
