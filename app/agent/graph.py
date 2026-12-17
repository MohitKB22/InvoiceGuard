"""The LangGraph graph.

    screen -> extract -> fetch_context -> retrieve_terms -> compare -> decide
                                                                        |-- clear  (rules passed: post with rule_check basis)
                                                                        '-- draft -> human_review (interrupt) -> apply_decision

``decide`` branches on the rule report alone. The only way to ``clear`` is an
empty flag list from deterministic checks; every other path stops at
``human_review`` until a person resumes the thread with a decision.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agent import actions
from app.agent.drafter import Drafter
from app.agent.reasoner import Reasoner, ReasonerInput
from app.agent.rules import RuleEngine, Terms
from app.agent.state import GraphState
from app.agent.terms import (
    POLICY_QUERIES,
    first_matching,
    governing_rate,
    payment_net_days,
    rate_query,
)
from app.agent.tools import ToolRegistry
from app.db.repository import InvoiceRepository
from app.domain import (
    CheckResult,
    Decision,
    Evidence,
    Flag,
    FlagType,
    InvoiceExtraction,
    InvoiceStatus,
    PurchaseOrder,
    ReviewAction,
    Vendor,
    canonical_hash,
)
from app.extraction.pdf import pdf_to_text
from app.extraction.router import ExtractionRouter
from app.guardrails.injection import InjectionScreen
from app.guardrails.output_checks import ground_model_flags
from app.guardrails.pii import Redactor
from app.integrations.approval_webhook import Notifier
from app.integrations.erp_client import ERPReader, ERPWriter, ReadOnlyERP
from app.observability import metrics
from app.observability.tracing import span
from app.retrieval.hybrid import HybridRetriever

BUYER_NAMES = ["Northwind Retail Pvt Ltd"]


@dataclass
class AgentDeps:
    repo: InvoiceRepository
    erp_reader: ERPReader
    erp_writer: ERPWriter
    retriever: HybridRetriever
    router: ExtractionRouter
    redactor: Redactor
    screen: InjectionScreen
    rules: RuleEngine
    reasoner: Reasoner
    drafter: Drafter
    notifier: Notifier
    public_base_url: str
    auto_clear_enabled: bool = True


def _node(name: str) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    def wrap(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        @functools.wraps(fn)
        def inner(state: GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            with span(f"node.{name}", **{"ig.invoice_id": state.get("invoice_id")}):
                try:
                    return fn(state)
                finally:
                    metrics.STAGE_SECONDS.labels(name).observe(time.perf_counter() - t0)
        return inner
    return wrap


def build_graph(deps: AgentDeps, checkpointer: Any) -> Any:
    ro_erp = ReadOnlyERP(deps.erp_reader)
    vendor_names = [v.name for v in deps.erp_reader.list_vendors()] + BUYER_NAMES

    def _raw_text(invoice_id: str) -> str:
        data = deps.repo.get_document(invoice_id)
        if data is None:
            raise LookupError(f"no document for invoice {invoice_id}")
        return pdf_to_text(data)

    @_node("screen")
    def screen(state: GraphState) -> dict[str, Any]:
        raw = _raw_text(state["invoice_id"])
        verdict = deps.screen.screen(raw)
        if verdict.suspicious:
            metrics.INJECTION_DETECTED.inc()
        redacted = deps.redactor.redact(raw, allow=vendor_names)
        model_text = deps.screen.sanitise(redacted.text)
        return {
            "model_text": model_text,
            "screen": {
                "suspicious": verdict.suspicious, "score": verdict.score, "rules": verdict.rules,
                "excerpts": [deps.redactor.redact(m.excerpt).text for m in verdict.matches][:5],
                "zero_width_chars": verdict.zero_width_chars, "pii_redacted": dict(redacted.entities),
                "redactor": deps.redactor.name, "chars": len(raw),
            },
        }

    @_node("extract")
    def extract(state: GraphState) -> dict[str, Any]:
        result = deps.router.extract(_raw_text(state["invoice_id"]), state["model_text"])
        return {
            "extraction": result.invoice.model_dump(mode="json"),
            "extraction_meta": {
                "confidence": result.confidence, "breakdown": result.confidence_breakdown,
                "extractor": result.extractor, "low_confidence": result.low_confidence,
                "attempts": [a.model_dump() for a in result.attempts],
            },
        }

    @_node("fetch_context")
    def fetch_context(state: GraphState) -> dict[str, Any]:
        inv = InvoiceExtraction.model_validate(state["extraction"])
        vendor = ro_erp.find_vendor(inv.vendor_tax_id, inv.vendor_name)
        po = ro_erp.get_po(inv.po_number) if inv.po_number else None
        prior: list[dict[str, Any]] = []
        if vendor is not None:
            for rec in deps.repo.find_prior(seq=state["seq"], vendor_id=vendor.vendor_id,
                                            invoice_number=inv.invoice_number, invoice_date=inv.invoice_date,
                                            total=inv.total, file_sha256=state["file_sha256"]):
                why = ("identical file received earlier" if rec.file_sha256 == state["file_sha256"]
                       else f"invoice number {rec.invoice_number} already received"
                       if rec.invoice_number == inv.invoice_number
                       else f"same date and total as invoice {rec.invoice_number}")
                prior.append({"source": "invoice", "ref": rec.id, "why": why, "number": rec.invoice_number})
            seen = {p["number"] for p in prior}
            for p in ro_erp.list_posted_invoices(vendor.vendor_id):
                if (p.approval_basis or {}).get("reference", "").startswith(state["invoice_id"]):
                    continue  # our own earlier write (retry after a crash)
                same_no = p.invoice_number == inv.invoice_number
                same_amt = p.invoice_date == inv.invoice_date and inv.total is not None and p.total == inv.total
                if (same_no or same_amt) and p.invoice_number not in seen:
                    why = (f"invoice number {p.invoice_number} already in the ERP ({p.status})" if same_no
                           else f"same date and total as ERP invoice {p.invoice_number} ({p.status})")
                    prior.append({"source": "erp", "ref": p.erp_invoice_id, "why": why, "number": p.invoice_number})
        return {
            "vendor": vendor.model_dump(mode="json") if vendor else None,
            "po": po.model_dump(mode="json") if po else None,
            "prior": prior,
        }

    @_node("retrieve_terms")
    def retrieve_terms(state: GraphState) -> dict[str, Any]:
        vendor = state.get("vendor")
        if not vendor:
            return {"terms": {}, "retrieval": {}}
        contract_id = vendor["contract_id"]
        inv = InvoiceExtraction.model_validate(state["extraction"])
        retrieval: dict[str, list[str]] = {}
        excerpts: dict[str, str] = {}
        rates: dict[str, Any] = {}
        for ln in inv.lines:
            hits = deps.retriever.search(contract_id, rate_query(ln.sku, ln.description, ln.unit))
            retrieval[f"rate_line_{ln.line_no}"] = [h.clause.clause_id for h in hits]
            excerpts.update({h.clause.clause_id: h.clause.text for h in hits})
            term = governing_rate(ln.sku or "", inv.invoice_date, hits) if ln.sku else None
            rates[str(ln.line_no)] = None if term is None else {
                "rate": str(term.rate), "unit": term.unit, "clause_id": term.clause_id,
                "effective_from": term.effective_from.isoformat() if term.effective_from else None,
            }
        policy: dict[str, str | None] = {}
        net_days = None
        for kind, query in POLICY_QUERIES.items():
            hits = deps.retriever.search(contract_id, query)
            retrieval[kind] = [h.clause.clause_id for h in hits]
            excerpts.update({h.clause.clause_id: h.clause.text for h in hits})
            clause = first_matching(kind, hits)
            policy[kind] = clause.clause_id if clause else None
            if kind == "payment" and clause is not None:
                net_days = payment_net_days(clause)
        return {
            "terms": {
                "rates": rates, "net_days": net_days, "payment_clause": policy["payment"],
                "quantity_clause": policy["quantity"], "duplicate_clause": policy["duplicate"],
                "po_clause": policy["po_required"], "excerpts": excerpts,
            },
            "retrieval": retrieval,
        }

    @_node("compare")
    def compare(state: GraphState) -> dict[str, Any]:
        inv = InvoiceExtraction.model_validate(state["extraction"])
        meta = state["extraction_meta"]
        vendor = Vendor.model_validate(state["vendor"]) if state.get("vendor") else None
        po = PurchaseOrder.model_validate(state["po"]) if state.get("po") else None
        terms = Terms.from_state(state.get("terms") or {})
        report = deps.rules.run(inv, vendor=vendor, po=po, terms=terms, prior=state.get("prior", []),
                                low_confidence=meta["low_confidence"])
        flags = list(report.flags)
        checks = list(report.checks)

        scr = state["screen"]
        checks.append(CheckResult(name="injection_screen", passed=not scr["suspicious"], detail=",".join(scr["rules"])))
        if scr["suspicious"]:
            flags.append(Flag(type=FlagType.INJECTION_SUSPECTED, severity="high", origin="guardrail",
                              message="Invoice text contains instructions aimed at automated systems.",
                              evidence=[Evidence(source="guardrail", ref=r, excerpt=e)
                                        for r, e in zip(scr["rules"], scr["excerpts"])]))
        checks.append(CheckResult(name="extraction_confidence", passed=not meta["low_confidence"],
                                  detail=f"{meta['confidence']:.2f} via {meta['extractor']}"))
        if meta["low_confidence"]:
            flags.append(Flag(type=FlagType.LOW_CONFIDENCE, severity="medium", origin="guardrail",
                              message=f"Extraction confidence {meta['confidence']:.2f} is below the threshold; "
                                      "fields need checking against the document.",
                              evidence=[Evidence(source="guardrail", ref=meta["extractor"],
                                                 excerpt=str(meta.get("breakdown")))]))

        tools = ToolRegistry(erp=ro_erp, retriever=deps.retriever,
                             contract_id=vendor.contract_id if vendor else None,
                             vendor_id=vendor.vendor_id if vendor else None)
        out = deps.reasoner.review(ReasonerInput(
            extraction=state["extraction"], purchase_order=state.get("po"), clauses=terms.excerpts,
            rule_flags=flags, checks=checks, tools=tools,
        ))
        retrieved_ids = {cid for ids in state.get("retrieval", {}).values() for cid in ids}
        retrieved_ids |= set(terms.excerpts)
        known = {(f.type, f.line_no) for f in flags}
        novel = [f for f in out.findings if (f.type, f.line_no) not in known]
        kept, dropped = ground_model_flags(novel, retrieved_ids)
        flags.extend(kept)
        for f in flags:
            metrics.FLAGS.labels(f.type.value, f.origin).inc()
        return {
            "flags": [f.model_dump(mode="json") for f in flags],
            "checks": [c.model_dump() for c in checks],
            "dropped_findings": [f.model_dump(mode="json") for f in dropped],
            "rationale": out.rationale,
            "reasoner": out.backend,
        }

    @_node("decide")
    def decide(state: GraphState) -> dict[str, Any]:
        flags = state.get("flags", [])
        report_hash = canonical_hash({"extraction": state["extraction"], "checks": state["checks"], "flags": flags})
        if not flags and deps.auto_clear_enabled and state.get("vendor"):
            reasons = ["all checks passed"]
            outcome = InvoiceStatus.AUTO_CLEARED
        else:
            reasons = sorted({f["type"] for f in flags}) or ["auto-clear disabled"]
            outcome = InvoiceStatus.NEEDS_REVIEW
        d = Decision(outcome=outcome, reasons=reasons, decided_by="rules", rule_report_hash=report_hash)
        return {"decision": d.model_dump(mode="json")}

    def route(state: GraphState) -> str:
        return "clear" if state["decision"]["outcome"] == InvoiceStatus.AUTO_CLEARED.value else "draft"

    @_node("clear")
    def clear(state: GraphState) -> dict[str, Any]:
        inv = InvoiceExtraction.model_validate(state["extraction"])
        vendor = state["vendor"]
        posted = actions.auto_clear(deps.erp_writer, deps.erp_reader, invoice_id=state["invoice_id"], inv=inv,
                                    vendor_id=vendor["vendor_id"], rule_report_hash=state["decision"]["rule_report_hash"])
        deps.repo.add_audit(state["invoice_id"], "erp_posted", actions.RULES_ACTOR,
                            {"erp_invoice_id": posted.erp_invoice_id, "basis": "rule_check",
                             "rule_report_hash": state["decision"]["rule_report_hash"]})
        return {"decision": {**state["decision"], "erp_invoice_id": posted.erp_invoice_id}}

    @_node("draft")
    def draft(state: GraphState) -> dict[str, Any]:
        inv = InvoiceExtraction.model_validate(state["extraction"])
        flags = [Flag.model_validate(f) for f in state.get("flags", [])]
        vendor = state.get("vendor") or {}
        d = deps.drafter.draft(inv, flags, vendor.get("email"))
        deps.notifier.notify_review(
            invoice_id=state["invoice_id"],
            summary={"invoice_number": inv.invoice_number, "vendor_name": inv.vendor_name, "total": inv.total},
            flags=flags, link=f"{deps.public_base_url.rstrip('/')}/invoices/{state['invoice_id']}",
        )
        return {"draft": d.model_dump(mode="json")}

    def human_review(state: GraphState) -> dict[str, Any]:
        decision = interrupt({
            "invoice_id": state["invoice_id"],
            "flags": state.get("flags", []),
            "draft": state.get("draft"),
            "actions": [a.value for a in ReviewAction],
        })
        return {"review": decision}

    @_node("apply_decision")
    def apply_decision(state: GraphState) -> dict[str, Any]:
        review = state["review"] or {}
        action = ReviewAction(review["action"])
        approver = review["approver"]
        inv = InvoiceExtraction.model_validate(state["extraction"])
        vendor = state.get("vendor")
        posted = actions.apply_human_decision(deps.erp_writer, deps.erp_reader, invoice_id=state["invoice_id"],
                                              inv=inv, vendor_id=vendor["vendor_id"] if vendor else None,
                                              action=action, approver=approver)
        outcome = {ReviewAction.APPROVE: InvoiceStatus.APPROVED, ReviewAction.REJECT: InvoiceStatus.REJECTED,
                   ReviewAction.DISPUTE: InvoiceStatus.DISPUTED, ReviewAction.HOLD: InvoiceStatus.ON_HOLD}[action]
        d = Decision(outcome=outcome, reasons=[f"reviewer {action.value}", *([review["note"]] if review.get("note") else [])],
                     decided_by=f"human:{approver}", rule_report_hash=state["decision"].get("rule_report_hash"),
                     erp_invoice_id=posted.erp_invoice_id if posted else None)
        deps.repo.add_audit(state["invoice_id"], f"human_{action.value}", approver,
                            {"note": review.get("note"), "erp_invoice_id": d.erp_invoice_id})
        return {"decision": d.model_dump(mode="json")}

    g = StateGraph(GraphState)
    for name, fn in [("screen", screen), ("extract", extract), ("fetch_context", fetch_context),
                     ("retrieve_terms", retrieve_terms), ("compare", compare), ("decide", decide),
                     ("clear", clear), ("draft", draft), ("human_review", human_review),
                     ("apply_decision", apply_decision)]:
        g.add_node(name, fn)
    g.add_edge(START, "screen")
    g.add_edge("screen", "extract")
    g.add_edge("extract", "fetch_context")
    g.add_edge("fetch_context", "retrieve_terms")
    g.add_edge("retrieve_terms", "compare")
    g.add_edge("compare", "decide")
    g.add_conditional_edges("decide", route, {"clear": "clear", "draft": "draft"})
    g.add_edge("clear", END)
    g.add_edge("draft", "human_review")
    g.add_edge("human_review", "apply_decision")
    g.add_edge("apply_decision", END)
    return g.compile(checkpointer=checkpointer)
