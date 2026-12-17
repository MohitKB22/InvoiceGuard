"""Hybrid clause retrieval: dense (pgvector) + BM25, fused with RRF, then reranked.

BM25 runs in Python over the one contract being searched. A contract has tens
to a few hundred clauses, so building the index per contract (and caching it)
is cheap, and it gives true BM25 scoring without a Postgres extension. Postgres
full-text ``ts_rank`` is not BM25 (no length normalisation or IDF saturation);
ParadeDB ``pg_search`` is, but adds an extension most managed Postgres lacks.
See docs/adr/0002-retrieval-design.md.
"""

from __future__ import annotations

import re
import threading

from rank_bm25 import BM25Okapi

from app.domain import Clause, RetrievedClause
from app.retrieval.embeddings import Embedder
from app.retrieval.reranker import Reranker
from app.retrieval.store import ClauseStore

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
CODE = re.compile(r"\b[A-Z]{2,6}(?:-[A-Z0-9]+)+\b")
STOP = frozenset(["a", "an", "the", "of", "for", "to", "and", "or", "in", "on", "at", "by", "is", "are", "be", "this", "that", "with", "as", "per", "from", "any", "each"])
RRF_K = 60


def tokenize(text: str) -> list[str]:
    out = []
    for tok in TOKEN.findall(text.lower()):
        if tok in STOP:
            continue
        out.append(tok)
        if "-" in tok:  # index item codes both whole and by part
            out.extend(p for p in tok.split("-") if p not in STOP)
    return out


def _doc(c: Clause) -> str:
    return f"{c.heading}. {c.text}"


class HybridRetriever:
    def __init__(
        self,
        store: ClauseStore,
        embedder: Embedder,
        reranker: Reranker,
        candidates: int = 20,
        top_k: int = 5,
    ) -> None:
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self.candidates, self.top_k = candidates, top_k
        self._bm25: dict[str, tuple[BM25Okapi, list[Clause]]] = {}
        self._lock = threading.Lock()

    def index(self, clauses: list[Clause]) -> int:
        vectors = self.embedder.embed_documents([_doc(c) for c in clauses])
        self.store.upsert(clauses, vectors)
        with self._lock:
            for cid in {c.contract_id for c in clauses}:
                self._bm25.pop(cid, None)
        return len(clauses)

    def _bm25_for(self, contract_id: str) -> tuple[BM25Okapi, list[Clause]] | None:
        with self._lock:
            hit = self._bm25.get(contract_id)
            if hit is None:
                clauses = self.store.clauses_for(contract_id)
                if not clauses:
                    return None
                hit = (BM25Okapi([tokenize(_doc(c)) for c in clauses]), clauses)
                self._bm25[contract_id] = hit
            return hit

    def search(self, contract_id: str, query: str, top_k: int | None = None) -> list[RetrievedClause]:
        k = top_k or self.top_k
        dense = self.store.dense_search(contract_id, self.embedder.embed_query(query), self.candidates)
        bm = self._bm25_for(contract_id)
        sparse: list[Clause] = []
        if bm is not None:
            index, clauses = bm
            scores = index.get_scores(tokenize(query))
            ranked = sorted(range(len(clauses)), key=lambda i: scores[i], reverse=True)
            sparse = [clauses[i] for i in ranked[: self.candidates] if scores[i] > 0]

        fused: dict[str, dict] = {}
        for rank, (c, _s) in enumerate(dense, start=1):
            fused.setdefault(c.clause_id, {"clause": c, "rrf": 0.0})
            fused[c.clause_id]["rrf"] += 1 / (RRF_K + rank)
            fused[c.clause_id]["dense_rank"] = rank
        for rank, c in enumerate(sparse, start=1):
            fused.setdefault(c.clause_id, {"clause": c, "rrf": 0.0})
            fused[c.clause_id]["rrf"] += 1 / (RRF_K + rank)
            fused[c.clause_id]["bm25_rank"] = rank
        if not fused:
            return []

        pool = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)[: self.candidates]
        rr = self.reranker.score(query, [_doc(p["clause"]) for p in pool])
        lo, hi = min(rr), max(rr)
        codes = set(CODE.findall(query))
        results = []
        for p, s in zip(pool, rr):
            norm = (s - lo) / (hi - lo) if hi > lo else 0.0
            code_bonus = 0.5 if codes and codes & set(CODE.findall(_doc(p["clause"]))) else 0.0
            final = norm + code_bonus + p["rrf"] * 10
            results.append(
                RetrievedClause(clause=p["clause"], score=round(final, 4), dense_rank=p.get("dense_rank"),
                                bm25_rank=p.get("bm25_rank"), rerank_score=round(s, 4))
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]
