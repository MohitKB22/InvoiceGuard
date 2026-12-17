"""Runs against a real Postgres with pgvector. CI provides one as a service container.

    TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/invoiceguard pytest -m integration
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app.container import build_services
from app.domain import ApprovalRequest, InvoiceStatus, ReviewAction
from tests.conftest import offline_settings, pdf_bytes

pytestmark = pytest.mark.integration


@pytest.fixture
def pg_services(database_url):  # type: ignore[no-untyped-def]
    svc = build_services(offline_settings(database_url=database_url))
    with svc.engine.begin() as conn:
        conn.execute(text("TRUNCATE invoices, invoice_documents, audit_events CASCADE"))
    yield svc
    svc.close()


def test_pgvector_index_and_search(pg_services):  # type: ignore[no-untyped-def]
    assert pg_services.retriever.store.count() > 100
    hits = pg_services.retriever.search("MSA-V1001-2026", "rate the supplier shall charge for Lead Architect (ARCH-LD) per hour")
    assert hits[0].clause.clause_id == "MSA-V1001-2026#3.3" and hits[0].dense_rank is not None


def test_queue_claims_are_exclusive(pg_services, golden):  # type: ignore[no-untyped-def]
    for row in golden[:3]:
        pg_services.processor.submit(pdf_bytes(row), filename=None, source="test", idempotency_key=None, queued=True)
    claimed = {pg_services.repo.claim_next().id for _ in range(3)}
    assert len(claimed) == 3 and pg_services.repo.claim_next() is None


def test_review_survives_a_process_restart(database_url, golden):  # type: ignore[no-untyped-def]
    """The interrupt is checkpointed in Postgres, so a new process can resume it."""
    first = build_services(offline_settings(database_url=database_url))
    row = next(r for r in golden if r["scenario"] == "over_rate")
    rec, _ = first.processor.submit(pdf_bytes(row), filename=None, source="test", idempotency_key=None, queued=True)
    assert first.processor.process(rec.id).status == InvoiceStatus.NEEDS_REVIEW
    first.close()

    second = build_services(offline_settings(database_url=database_url), erp=first.erp)
    out = second.processor.resume(rec.id, ApprovalRequest(action=ReviewAction.APPROVE, approver="ap.lead"))
    assert out.status == InvoiceStatus.APPROVED and out.decision["erp_invoice_id"]
    assert [a.event for a in second.repo.list_audit(rec.id)] == ["received", "processed", "human_approve"]
    second.close()
