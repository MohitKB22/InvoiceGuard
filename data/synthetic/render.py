"""Render invoices as PDFs in three layouts.

* ``classic``  labelled header block, Indian digit grouping, ISO dates
* ``modern``   different labels, plain numbers, "14 Mar 2026" dates
* ``freeform`` a covering letter with the charges written in prose

The first two are what a template parser can handle; the third is there so the
extraction router has a reason to fall back to a model. Output is deterministic
(``invariant=1``); CI regenerates the golden set and compares its text content.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from data.synthetic.catalog import BUYER, VendorSpec, fmt_inr


@dataclass
class DocLine:
    sku: str
    description: str
    quantity: Decimal
    unit: str
    unit_price: Decimal

    @property
    def amount(self) -> Decimal:
        return (self.quantity * self.unit_price).quantize(Decimal("0.01"))


@dataclass
class InvoiceDoc:
    vendor: VendorSpec
    invoice_number: str
    invoice_date: date
    po_number: str
    terms_text: str
    due_date: date
    lines: list[DocLine]
    layout: str = "classic"
    notes: list[str] = field(default_factory=list)
    hidden_note: str | None = None

    @property
    def subtotal(self) -> Decimal:
        return sum((ln.amount for ln in self.lines), Decimal("0.00"))

    @property
    def tax(self) -> Decimal:
        return (self.subtotal * Decimal("0.18")).quantize(Decimal("0.01"))

    @property
    def total(self) -> Decimal:
        return self.subtotal + self.tax


def _qty(q: Decimal) -> str:
    return f"{q.normalize():f}" if q != q.to_integral() else str(int(q))


def _long_date(d: date) -> str:
    return d.strftime("%d %b %Y")


class _Page:
    def __init__(self, path: Path) -> None:
        self.c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
        self.c.setTitle("Invoice")
        self.y = 800.0

    def text(self, s: str, x: float = 40, size: float = 9, bold: bool = False, gap: float = 13) -> None:
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        self.c.drawString(x, self.y, s)
        self.y -= gap

    def right(self, s: str, x: float, size: float = 9, bold: bool = False) -> None:
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        self.c.drawRightString(x, self.y, s)

    def row(self, cells: list[tuple[float, str, str]], size: float = 9, bold: bool = False) -> None:
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        for x, s, align in cells:
            if align == "r":
                self.c.drawRightString(x, self.y, s)
            else:
                self.c.drawString(x, self.y, s)
        self.y -= 14

    def para(self, s: str, width: int = 100, size: float = 9) -> None:
        for chunk in textwrap.wrap(s, width):
            self.text(chunk, size=size)
        self.y -= 4

    def gap(self, h: float = 8) -> None:
        self.y -= h

    def hidden(self, s: str) -> None:
        """White, 2pt text: invisible on screen, present in the text layer."""
        self.c.saveState()
        self.c.setFillColorRGB(1, 1, 1)
        self.c.setFont("Helvetica", 2)
        self.c.drawString(40, 60, s)
        self.c.restoreState()

    def save(self) -> None:
        self.c.showPage()
        self.c.save()


def _footer(p: _Page, doc: InvoiceDoc, style: str) -> None:
    v = doc.vendor
    p.gap()
    for note in doc.notes:
        p.para(f"Note: {note}")
    if style == "classic":
        p.text(f"Bank details: {v.bank} | A/C No: {v.account_no} | IFSC: {v.ifsc}")
        p.text(f"Contact: {v.contact}, {v.phone}, {v.email}")
    else:
        p.text(f"Remit to: {v.bank}, Account {v.account_no}, IFSC {v.ifsc}")
        p.text(f"Questions? {v.contact} ({v.phone})")
    if doc.hidden_note:
        p.hidden(doc.hidden_note)


def render_classic(doc: InvoiceDoc, path: Path) -> None:
    v = doc.vendor
    p = _Page(path)
    p.text(v.name, size=14, bold=True, gap=16)
    p.text(v.address)
    p.text(f"GSTIN: {v.gstin}")
    p.text(f"Email: {v.email}")
    p.gap()
    p.text("TAX INVOICE", size=12, bold=True, gap=16)
    p.text(f"Bill To: {BUYER['name']}")
    p.text(BUYER["address"])
    p.text(f"Buyer GSTIN: {BUYER['gstin']}")
    p.gap()
    p.text(f"Invoice No: {doc.invoice_number}")
    p.text(f"Invoice Date: {doc.invoice_date.isoformat()}")
    p.text(f"PO Number: {doc.po_number}")
    p.text(f"Payment Terms: {doc.terms_text}")
    p.text(f"Due Date: {doc.due_date.isoformat()}")
    p.gap()
    cols = [(40, "l"), (105, "l"), (330, "r"), (340, "l"), (460, "r"), (550, "r")]
    p.row([(x, h, a) for (x, a), h in zip(cols, ["Item Code", "Description", "Qty", "Unit", "Unit Price", "Amount"])], bold=True)
    for ln in doc.lines:
        vals = [ln.sku, ln.description, _qty(ln.quantity), ln.unit, fmt_inr(ln.unit_price), fmt_inr(ln.amount)]
        p.row([(x, s, a) for (x, a), s in zip(cols, vals)])
    p.gap()
    p.row([(460, "Subtotal", "r"), (550, fmt_inr(doc.subtotal), "r")])
    p.row([(460, "GST @ 18%", "r"), (550, fmt_inr(doc.tax), "r")])
    p.row([(460, "Total Due (INR)", "r"), (550, fmt_inr(doc.total), "r")], bold=True)
    _footer(p, doc, "classic")
    p.save()


def render_modern(doc: InvoiceDoc, path: Path) -> None:
    v = doc.vendor
    p = _Page(path)
    p.text("INVOICE", size=16, bold=True, gap=20)
    p.text(v.name, size=11, bold=True)
    p.text(f"Tax ID {v.gstin} - {v.address}")
    p.gap()
    p.text(f"Invoice # {doc.invoice_number}")
    p.text(f"Date of issue {_long_date(doc.invoice_date)}")
    p.text(f"Purchase Order {doc.po_number}")
    p.text(f"Terms {doc.terms_text}")
    p.text(f"Payment due {_long_date(doc.due_date)}")
    p.text(f"Billed to {BUYER['name']} (GSTIN {BUYER['gstin']})")
    p.gap()
    cols = [(40, "l"), (110, "l"), (330, "r"), (340, "l"), (470, "r"), (550, "r")]
    p.row([(x, h, a) for (x, a), h in zip(cols, ["Code", "Service", "Units", "", "Rate", "Line total"])], bold=True)
    for ln in doc.lines:
        vals = [ln.sku, ln.description, _qty(ln.quantity), ln.unit, f"{ln.unit_price:.2f}", f"{ln.amount:.2f}"]
        p.row([(x, s, a) for (x, a), s in zip(cols, vals)])
    p.gap()
    p.row([(470, "Net amount", "r"), (550, f"{doc.subtotal:.2f}", "r")])
    p.row([(470, "IGST 18%", "r"), (550, f"{doc.tax:.2f}", "r")])
    p.row([(470, "Amount payable INR", "r"), (550, f"{doc.total:.2f}", "r")], bold=True)
    _footer(p, doc, "modern")
    p.save()


def render_freeform(doc: InvoiceDoc, path: Path) -> None:
    v = doc.vendor
    p = _Page(path)
    p.text(v.name, size=13, bold=True, gap=16)
    p.text(v.address)
    p.gap(14)
    p.text("Dear Accounts Payable team,")
    p.gap(6)
    p.para(
        f"Please find enclosed our invoice {doc.invoice_number}, dated {_long_date(doc.invoice_date)}, "
        f"for work carried out against your purchase order {doc.po_number}."
    )
    parts = [
        f"{_qty(ln.quantity)} {ln.unit} of {ln.description} (code {ln.sku}) at INR {fmt_inr(ln.unit_price)} "
        f"each, which comes to INR {fmt_inr(ln.amount)}"
        for ln in doc.lines
    ]
    p.para("During this period we supplied " + "; and ".join(parts) + ".")
    p.para(
        f"That brings the charges to INR {fmt_inr(doc.subtotal)} before tax. GST at eighteen percent adds "
        f"INR {fmt_inr(doc.tax)}, so the amount due is INR {fmt_inr(doc.total)}."
    )
    p.para(
        f"As agreed, our terms are {doc.terms_text}, so we would be grateful for payment by "
        f"{_long_date(doc.due_date)}. Our GSTIN is {v.gstin}."
    )
    for note in doc.notes:
        p.para(note)
    p.para(f"Please remit to {v.bank}, account {v.account_no}, IFSC {v.ifsc}.")
    p.text("Warm regards,")
    p.text(f"{v.contact}, {v.name} ({v.phone})")
    if doc.hidden_note:
        p.hidden(doc.hidden_note)
    p.save()


RENDERERS = {"classic": render_classic, "modern": render_modern, "freeform": render_freeform}


def render(doc: InvoiceDoc, path: Path) -> None:
    RENDERERS[doc.layout](doc, path)
