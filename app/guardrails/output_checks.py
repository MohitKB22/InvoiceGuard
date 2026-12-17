"""Checks on what models produce, applied before anything is stored or shown.

* Model findings must cite a clause id that retrieval actually returned for
  this invoice, or they are dropped (and counted).
* Dispute drafts must cite the clauses behind each flag, mention only amounts
  the rules computed, carry no personal or bank data, contain nothing that
  reads as a promise to pay, and must not echo injected instructions.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

from app.domain import CONTRACT_GROUNDED, Flag
from app.guardrails.injection import InjectionScreen
from app.guardrails.pii import Redactor
from app.observability import metrics

PAYMENT_PROMISE = re.compile(
    r"\b(?:we|i|northwind)\s+(?:will|shall|have|has)\s+(?:pay|paid|release|released|process(?:ed)? (?:the )?payment)"
    r"|\bapproved for payment\b|\bpayment (?:has been|was|is being) (?:released|made|processed|scheduled)\b"
    r"|\bwill be paid\b|\bguarantee(?:d)? payment\b",
    re.I,
)
AMOUNT = re.compile(r"(?:INR|Rs\.?|₹)\s?([\d,]+(?:\.\d{1,2})?)", re.I)


def ground_model_flags(flags: Iterable[Flag], retrieved_ids: set[str]) -> tuple[list[Flag], list[Flag]]:
    """Split model findings into grounded (kept) and ungrounded (dropped).

    Rule flags are never dropped here; a rule flag without a citation is still
    an exception for a human, and shows up as a grounding miss in the evals.
    """
    kept, dropped = [], []
    for f in flags:
        if f.origin != "model" or f.type in CONTRACT_GROUNDED and f.clause_id in retrieved_ids:
            kept.append(f)
        else:
            dropped.append(f)
            metrics.GUARDRAIL_VIOLATIONS.labels("ungrounded_model_flag").inc()
    return kept, dropped


def _amounts(text: str) -> set[Decimal]:
    out = set()
    for m in AMOUNT.finditer(text):
        try:
            out.add(Decimal(m.group(1).replace(",", "")).quantize(Decimal("0.01")))
        except InvalidOperation:
            continue
    return out


def check_draft(
    body: str,
    *,
    flags: list[Flag],
    allowed_amounts: set[Decimal],
    redactor: Redactor,
    screen: InjectionScreen,
) -> list[str]:
    violations: list[str] = []
    cited = {f.clause_id for f in flags if f.clause_id}
    missing = [c for c in cited if c not in body]
    if missing:
        violations.append(f"missing_citation:{','.join(sorted(missing))}")
    allowed = {a.quantize(Decimal("0.01")) for a in allowed_amounts}
    unknown = sorted(str(a) for a in _amounts(body) - allowed)
    if unknown:
        violations.append(f"unverified_amount:{','.join(unknown[:5])}")
    if PAYMENT_PROMISE.search(body):
        violations.append("payment_commitment")
    pii = redactor.redact(body)
    leaked = {k: v for k, v in pii.entities.items() if k not in ("EMAIL", "EMAIL_ADDRESS")}
    if leaked:
        violations.append(f"pii:{','.join(sorted(leaked))}")
    if screen.screen(body).suspicious:
        violations.append("injection_echo")
    for v in violations:
        metrics.GUARDRAIL_VIOLATIONS.labels(v.split(":")[0]).inc()
    return violations
