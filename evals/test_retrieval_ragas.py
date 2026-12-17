"""Retrieval quality with Ragas' ID-based context metrics (no LLM judge needed).

Each invoice's reference contexts are the clause ids the oracle says it needs
(governing rate clauses, payment, quantity, duplicate and PO clauses). Retrieved
contexts are the clause ids the agent pulled for that invoice.
"""

from __future__ import annotations

import asyncio
import statistics

import pytest

ragas = pytest.importorskip("ragas")
from ragas import SingleTurnSample  # noqa: E402
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall  # noqa: E402


def _samples(runs):  # type: ignore[no-untyped-def]
    for run in runs:
        retrieved = sorted({cid for ids in ((run.record.screen or {}).get("retrieval") or {}).values() for cid in ids})
        if retrieved:
            yield run.label["id"], SingleTurnSample(retrieved_context_ids=retrieved,
                                                    reference_context_ids=run.label["relevant_clause_ids"])


def test_context_recall_and_precision(offline_runs):  # type: ignore[no-untyped-def]
    runs, _ = offline_runs
    recall_m, prec_m = IDBasedContextRecall(), IDBasedContextPrecision()

    async def score():  # type: ignore[no-untyped-def]
        rows = []
        for inv_id, s in _samples(runs):
            rows.append((inv_id, await recall_m.single_turn_ascore(s), await prec_m.single_turn_ascore(s)))
        return rows

    rows = asyncio.run(score())
    recall = statistics.mean(r for _, r, _ in rows)
    precision = statistics.mean(p for _, _, p in rows)
    misses = [i for i, r, _ in rows if r < 1.0]
    print(f"ragas id-based context recall={recall:.3f} precision={precision:.3f} misses={misses}")
    assert recall >= 0.95, misses
    # Precision is low by design: retrieval returns top-k per query so the reasoner sees
    # neighbouring clauses (amendments, distractors). Guard against it collapsing.
    assert precision >= 0.2
