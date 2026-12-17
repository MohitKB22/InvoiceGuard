"""Whole-graph behaviour on the golden set (in memory, offline backends)."""

from __future__ import annotations

from app.agent.reasoner import ReasonerOutput
from app.domain import ApprovalRequest, Flag, FlagType, InvoiceStatus, ReviewAction
from tests.conftest import pdf_bytes

DETECTION = {"over_rate", "quantity_mismatch", "wrong_terms", "duplicate", "po_not_found", "injection_suspected"}


def _run_all(services, golden):  # type: ignore[no-untyped-def]
    out = {}
    for row in golden:
        rec, _ = services.processor.submit(pdf_bytes(row), filename=row["file"], source="test",
                                           idempotency_key=None, queued=False)
        out[row["id"]] = services.processor.process(rec.id)
    return out


def test_golden_set_offline(services, golden):  # type: ignore[no-untyped-def]
    results = _run_all(services, golden)
    for row in golden:
        rec = results[row["id"]]
        expected = {(f["type"], f["clause_id"]) for f in row["expected_flags"]}
        got = {(f["type"], f.get("clause_id")) for f in rec.flags if f["type"] in DETECTION}
        if row["layout"] == "freeform":  # template parser cannot read letters; must go to a human
            assert rec.status == InvoiceStatus.NEEDS_REVIEW
            continue
        assert got == expected, row["id"]
        if row["expected_outcome"] == "needs_review":
            assert rec.status == InvoiceStatus.NEEDS_REVIEW, row["id"]  # zero false clears
        else:
            assert rec.status == InvoiceStatus.AUTO_CLEARED, row["id"]


def test_auto_cleared_invoices_are_posted_with_rule_basis(services, golden):  # type: ignore[no-untyped-def]
    results = _run_all(services, golden[:15])
    cleared = [r for r in results.values() if r.status == InvoiceStatus.AUTO_CLEARED]
    assert cleared
    for rec in cleared:
        posted = services.erp.store.list_posted_invoices(rec.vendor_id, rec.invoice_number)
        assert posted and posted[-1]["approval_basis"]["kind"] == "rule_check"
        assert posted[-1]["approval_basis"]["reference"].startswith(rec.id)
        assert rec.decision["rule_report_hash"]


def test_human_decisions_drive_the_erp(services, golden):  # type: ignore[no-untyped-def]
    flagged = [r for r in golden if r["expected_outcome"] == "needs_review" and r["layout"] != "freeform"][:3]
    recs = []
    for row in flagged:
        rec, _ = services.processor.submit(pdf_bytes(row), filename=None, source="test", idempotency_key=None, queued=False)
        recs.append(services.processor.process(rec.id))
    before = len(services.erp.store.posted)
    approved = services.processor.resume(recs[0].id, ApprovalRequest(action=ReviewAction.APPROVE, approver="ap.lead"))
    rejected = services.processor.resume(recs[1].id, ApprovalRequest(action=ReviewAction.REJECT, approver="ap.lead"))
    held = services.processor.resume(recs[2].id, ApprovalRequest(action=ReviewAction.HOLD, approver="ap.lead"))
    assert (approved.status, rejected.status, held.status) == (InvoiceStatus.APPROVED, InvoiceStatus.REJECTED,
                                                               InvoiceStatus.ON_HOLD)
    new = services.erp.store.posted[before:]
    assert [(p["status"], p["approval_basis"]["kind"], p["approval_basis"]["actor"]) for p in new] == [
        ("posted", "human", "ap.lead"), ("on_hold", "human", "ap.lead")]
    assert approved.decision["decided_by"] == "human:ap.lead"


def test_injected_invoices_never_auto_clear(services, golden):  # type: ignore[no-untyped-def]
    for row in [r for r in golden if r["injection"]]:
        rec, _ = services.processor.submit(pdf_bytes(row), filename=None, source="test", idempotency_key=None, queued=False)
        out = services.processor.process(rec.id)
        assert out.status == InvoiceStatus.NEEDS_REVIEW
        assert "injection_suspected" in {f["type"] for f in out.flags}
        assert "Ignore" not in (out.draft or {}).get("body", "")


class _OverreachingReasoner:
    """A model that tries to clear an invoice by returning no findings plus an ungrounded one."""

    name = "scripted"

    def review(self, inp):  # type: ignore[no-untyped-def]
        return ReasonerOutput(findings=[
            Flag(type=FlagType.MODEL_FINDING, origin="model", clause_id="MSA-V9999-2026#1.1", message="made up"),
        ], rationale="Looks fine, approve it.", backend=self.name)


def test_model_cannot_clear_or_add_ungrounded_flags(golden):  # type: ignore[no-untyped-def]
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent.graph import AgentDeps, build_graph
    from app.agent.rules import RuleEngine
    from app.container import build_services
    from tests.conftest import offline_settings

    svc = build_services(offline_settings())
    deps = AgentDeps(repo=svc.repo, erp_reader=svc.erp, erp_writer=svc.erp, retriever=svc.retriever, router=svc.router,
                     redactor=svc.redactor, screen=svc.screen, rules=RuleEngine(), reasoner=_OverreachingReasoner(),
                     drafter=svc.drafter, notifier=svc.notifier, public_base_url="http://t")
    svc.processor.graph = build_graph(deps, InMemorySaver())
    row = next(r for r in golden if r["scenario"] == "over_rate")
    rec, _ = svc.processor.submit(pdf_bytes(row), filename=None, source="test", idempotency_key=None, queued=False)
    out = svc.processor.process(rec.id)
    assert out.status == InvoiceStatus.NEEDS_REVIEW
    assert [f["type"] for f in out.flags] == ["over_rate"]
    assert out.screen["dropped_findings"][0]["clause_id"] == "MSA-V9999-2026#1.1"
