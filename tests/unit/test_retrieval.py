from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from app.agent.terms import (
    POLICY_QUERIES,
    first_matching,
    governing_rate,
    parse_rate,
    payment_net_days,
    rate_query,
)
from app.retrieval.chunking import load_contracts, parse_contract
from app.retrieval.embeddings import HashEmbedder
from app.retrieval.hybrid import HybridRetriever, tokenize
from app.retrieval.reranker import LexicalReranker
from app.retrieval.store import InMemoryClauseStore
from tests.conftest import GOLDEN


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    r = HybridRetriever(InMemoryClauseStore(), HashEmbedder(384), LexicalReranker(), candidates=20, top_k=5)
    r.index(load_contracts(GOLDEN / "contracts"))
    return r


def test_chunking_gives_stable_clause_ids_and_amendment_dates():
    clauses = parse_contract((GOLDEN / "contracts" / "MSA-V1001-2026.txt").read_text())
    ids = [c.clause_id for c in clauses]
    assert "MSA-V1001-2026#3.1" in ids and "MSA-V1001-2026#A1.1" in ids and len(ids) == len(set(ids))
    amendment = next(c for c in clauses if c.section == "A1.1")
    assert amendment.effective_date == date(2026, 7, 1)
    assert next(c for c in clauses if c.section == "3.1").effective_date == date(2026, 1, 1)


def test_tokenizer_keeps_item_codes_whole_and_split():
    toks = tokenize("Senior Consultant (CONS-SR) per hour")
    assert "cons-sr" in toks and "cons" in toks and "sr" in toks


def test_rate_parser_ignores_distractors():
    clauses = {c.section: c for c in parse_contract((GOLDEN / "contracts" / "MSA-V1001-2026.txt").read_text())}
    assert parse_rate(clauses["3.1"]).rate == Decimal("4500.00")
    assert parse_rate(clauses["3.4"]) is None  # "1.25 times the applicable rate"
    assert parse_rate(clauses["4.2"]) is None  # late-payment interest
    assert payment_net_days(clauses["4.1"]) == 45


def test_rate_search_finds_the_item_clause(retriever):  # type: ignore[no-untyped-def]
    hits = retriever.search("MSA-V1002-2026", rate_query("CLD-STO", "Block storage", "GB-month"))
    assert hits[0].clause.clause_id == "MSA-V1002-2026#3.2"


def test_amendment_governs_after_its_effective_date(retriever):  # type: ignore[no-untyped-def]
    hits = retriever.search("MSA-V1001-2026", rate_query("CONS-SR", "Senior Consultant", "hour"))
    before = governing_rate("CONS-SR", date(2026, 6, 30), hits)
    after = governing_rate("CONS-SR", date(2026, 7, 1), hits)
    assert (before.rate, before.clause_id) == (Decimal("4500.00"), "MSA-V1001-2026#3.1")
    assert (after.rate, after.clause_id) == (Decimal("4800.00"), "MSA-V1001-2026#A1.1")


@pytest.mark.parametrize("kind,section", [("payment", "4.1"), ("quantity", "5.1"), ("duplicate", "6.2"),
                                          ("po_required", "6.1")])
def test_policy_clauses_found_for_every_contract(retriever, kind, section):  # type: ignore[no-untyped-def]
    for path in sorted((GOLDEN / "contracts").glob("*.txt")):
        cid = path.stem
        clause = first_matching(kind, retriever.search(cid, POLICY_QUERIES[kind]))
        assert clause is not None and clause.clause_id == f"{cid}#{section}", (cid, kind)


def test_search_is_scoped_to_one_contract(retriever):  # type: ignore[no-untyped-def]
    hits = retriever.search("MSA-V1005-2026", rate_query("CONS-SR", "Senior Consultant", "hour"))
    assert all(h.clause.contract_id == "MSA-V1005-2026" for h in hits)


def test_index_currency_check_detects_an_embedder_change():
    from app.retrieval.indexer import index_directory, index_is_current

    r = HybridRetriever(InMemoryClauseStore(), HashEmbedder(384), LexicalReranker())
    assert not index_is_current(r, GOLDEN / "contracts")
    index_directory(r, GOLDEN / "contracts")
    assert index_is_current(r, GOLDEN / "contracts")
    r.embedder = HashEmbedder(384)
    r.embedder._vec = lambda text: [1.0] + [0.0] * 383  # a different model
    assert not index_is_current(r, GOLDEN / "contracts")
