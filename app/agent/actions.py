"""The only code that writes to the ERP.

Two entry points, two kinds of authority:

* ``auto_clear``           called by the graph's ``clear`` node when the rule
                           engine found nothing. Basis ``rule_check``, referencing
                           the hash of the rule report that passed.
* ``apply_human_decision`` called after a reviewer's click. Basis ``human``,
                           naming the approver.

Neither is reachable from a model: they are not tools, and the graph only
reaches ``clear`` through a deterministic branch on the rule report.
"""

from __future__ import annotations

import logging

from app.domain import ApprovalBasis, InvoiceExtraction, PostedInvoice, ReviewAction
from app.integrations.erp_client import ERPDuplicate, ERPReader, ERPWriter
from app.observability import metrics

log = logging.getLogger(__name__)
RULES_ACTOR = "invoiceguard-rules"


def _existing(reader: ERPReader, vendor_id: str, inv: InvoiceExtraction, invoice_id: str) -> PostedInvoice | None:
    """A retry after a crash may find our own earlier write; treat that as success."""
    for p in reader.list_posted_invoices(vendor_id, inv.invoice_number):
        ref = (p.approval_basis or {}).get("reference", "")
        if ref.startswith(invoice_id):
            return p
    return None


def auto_clear(writer: ERPWriter, reader: ERPReader, *, invoice_id: str, inv: InvoiceExtraction,
               vendor_id: str, rule_report_hash: str) -> PostedInvoice:
    basis = ApprovalBasis(kind="rule_check", reference=f"{invoice_id}:{rule_report_hash[:16]}", actor=RULES_ACTOR)
    try:
        posted = writer.post_invoice(inv, vendor_id, basis)
    except ERPDuplicate:
        posted = _existing(reader, vendor_id, inv, invoice_id)
        if posted is None:
            raise
    metrics.ERP_WRITES.labels("rule_check", "post").inc()
    return posted


def apply_human_decision(writer: ERPWriter, reader: ERPReader, *, invoice_id: str, inv: InvoiceExtraction,
                         vendor_id: str | None, action: ReviewAction, approver: str) -> PostedInvoice | None:
    if action in (ReviewAction.REJECT, ReviewAction.DISPUTE):
        return None  # nothing enters the payment run
    if vendor_id is None:
        raise ValueError("cannot post an invoice for an unknown vendor; add the vendor to the master first")
    basis = ApprovalBasis(kind="human", reference=f"{invoice_id}:approval", actor=approver)
    write = writer.post_invoice if action == ReviewAction.APPROVE else writer.hold_invoice
    try:
        posted = write(inv, vendor_id, basis)
    except ERPDuplicate:
        posted = _existing(reader, vendor_id, inv, invoice_id)
        if posted is None:
            raise
    metrics.ERP_WRITES.labels("human", "post" if action == ReviewAction.APPROVE else "hold").inc()
    return posted
