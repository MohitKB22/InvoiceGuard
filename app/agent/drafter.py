"""Dispute drafts for the reviewer to send, edit or discard. Nothing is sent automatically.

Claude writes the draft from the flags (facts, clause ids, computed amounts).
The draft then has to pass ``check_draft``: cite every clause behind a flag,
mention no amount the rules did not compute, carry no personal or bank data,
contain no promise to pay and no echoed instructions. A draft that fails is
replaced by the template draft, and the violations are kept for the record.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Protocol

from app.agent.rules import money
from app.domain import DisputeDraft, Flag, FlagType, InvoiceExtraction
from app.guardrails.injection import InjectionScreen
from app.guardrails.output_checks import check_draft
from app.guardrails.pii import Redactor
from app.integrations.llm import AnthropicLLM, tool_input

VENDOR_FACING = {FlagType.OVER_RATE, FlagType.QUANTITY_MISMATCH, FlagType.WRONG_TERMS, FlagType.DUPLICATE,
                 FlagType.PO_NOT_FOUND, FlagType.MATH_MISMATCH, FlagType.MODEL_FINDING}
_NUM = re.compile(r"[\d,]+\.\d{2}")


def allowed_amounts(inv: InvoiceExtraction, flags: list[Flag]) -> set[Decimal]:
    out: set[Decimal] = {a for a in (inv.subtotal, inv.tax, inv.total) if a is not None}
    for ln in inv.lines:
        out |= {ln.unit_price, ln.amount}
    for f in flags:
        if f.amount_at_risk is not None:
            out.add(f.amount_at_risk)
        for s in (f.expected, f.actual, f.message):
            for m in _NUM.findall(s or ""):
                out.add(Decimal(m.replace(",", "")))
    return {a.quantize(Decimal("0.01")) for a in out}


class Drafter(Protocol):
    name: str

    def draft(self, inv: InvoiceExtraction, flags: list[Flag], vendor_email: str | None) -> DisputeDraft: ...


class TemplateDrafter:
    name = "template"

    def draft(self, inv: InvoiceExtraction, flags: list[Flag], vendor_email: str | None) -> DisputeDraft:
        vendor_flags = [f for f in flags if f.type in VENDOR_FACING]
        ref = f"invoice {inv.invoice_number or '(no number)'}" + (f" against PO {inv.po_number}" if inv.po_number else "")
        if not vendor_flags:
            body = "\n".join([
                f"Internal note on {ref} from {inv.vendor_name or 'an unidentified vendor'}.",
                "",
                "This invoice was routed for review for the following reasons:",
                *[f"- {f.message}" for f in flags],
                "",
                "No message to the vendor is proposed. Please review the evidence before deciding.",
            ])
            return DisputeDraft(subject=f"Internal review: {ref}", body=body, to=None, generated_by=self.name)

        lines = [
            f"Dear {inv.vendor_name or 'Supplier'} accounts team,",
            "",
            f"We have reviewed {ref} and are unable to process it as submitted. Please see the points below.",
            "",
        ]
        for i, f in enumerate(vendor_flags, start=1):
            cite = f" (contract clause {f.clause_id})" if f.clause_id else ""
            lines.append(f"{i}. {f.message}{cite}")
            if f.expected and f.actual:
                lines.append(f"   Expected: {f.expected}. Invoiced: {f.actual}.")
            if f.amount_at_risk is not None:
                lines.append(f"   Amount in question: {money(f.amount_at_risk)}.")
        lines += [
            "",
            "Please send a corrected invoice or a credit note for the amounts in question, quoting the original "
            "invoice number. We will review the invoice again once we receive it.",
            "",
            "Regards,",
            "Accounts Payable, Northwind Retail Pvt Ltd",
        ]
        return DisputeDraft(subject=f"Query on {ref}", body="\n".join(lines), to=vendor_email, generated_by=self.name)


SYSTEM = """You draft a short, courteous dispute email from a buyer's accounts-payable team to a supplier.
Use only the facts provided. For every issue, cite its contract clause id exactly as given (e.g. MSA-V1001-2026#3.1)
and use only the amounts provided, formatted as INR with two decimals. Ask for a corrected invoice or credit note.
Never promise, schedule or imply payment. Do not include bank details, phone numbers or personal names other
than the supplier's company name. Call write_dispute once."""

TOOL = {
    "name": "write_dispute",
    "description": "Return the email subject and body.",
    "input_schema": {
        "type": "object",
        "properties": {"subject": {"type": "string", "maxLength": 160}, "body": {"type": "string", "maxLength": 3000}},
        "required": ["subject", "body"],
    },
}


class AnthropicDrafter:
    name = "anthropic"

    def __init__(self, llm: AnthropicLLM, model: str, redactor: Redactor, screen: InjectionScreen) -> None:
        self._llm, self._model, self._redactor, self._screen = llm, model, redactor, screen
        self._fallback = TemplateDrafter()

    def draft(self, inv: InvoiceExtraction, flags: list[Flag], vendor_email: str | None) -> DisputeDraft:
        vendor_flags = [f for f in flags if f.type in VENDOR_FACING]
        if not vendor_flags:
            return self._fallback.draft(inv, flags, vendor_email)
        facts: dict[str, Any] = {
            "supplier": inv.vendor_name, "invoice_number": inv.invoice_number, "po_number": inv.po_number,
            "issues": [{"clause_id": f.clause_id, "message": f.message, "expected": f.expected, "invoiced": f.actual,
                        "amount_in_question": money(f.amount_at_risk) if f.amount_at_risk is not None else None}
                       for f in vendor_flags],
        }
        try:
            resp = self._llm.create(model=self._model, purpose="drafting", system=SYSTEM,
                                    messages=[{"role": "user", "content": json.dumps(facts, default=str)}],
                                    tools=[TOOL], tool_choice={"type": "tool", "name": "write_dispute"}, max_tokens=1200)
            out = tool_input(resp, "write_dispute") or {}
            draft = DisputeDraft(subject=str(out.get("subject", ""))[:160], body=str(out.get("body", "")),
                                 to=vendor_email, generated_by=self.name)
        except Exception as exc:
            fb = self._fallback.draft(inv, flags, vendor_email)
            fb.violations = [f"model_error:{exc.__class__.__name__}"]
            return fb
        violations = check_draft(draft.body, flags=vendor_flags, allowed_amounts=allowed_amounts(inv, flags),
                                 redactor=self._redactor, screen=self._screen)
        if violations or not draft.body.strip():
            fb = self._fallback.draft(inv, flags, vendor_email)
            fb.checks_passed, fb.violations = False, violations or ["empty_draft"]
            return fb
        return draft
