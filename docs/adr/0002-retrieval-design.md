# ADR 0002: Retrieval design

**Status:** accepted · **Date:** 2026-12-16

## Context

Every flag must cite the contract clause it relies on, and the clause has to be the one that
*governs*: a rate amendment effective 1 July replaces the base rate only for work on or after that
date. Contracts mix real terms with distractors that share vocabulary ("1.25 times the applicable
rate", "interest at 1% per month", "GST at the prevailing rate").

## Decision

1. **Chunk by clause**, one chunk per numbered clause, with a stable id `<contract_id>#<section>`
   and the clause's effective date. A chunk straddling two clauses would make citations ambiguous.
2. **Hybrid search scoped to one contract.** Dense (bge-small-en-v1.5, 384-d, pgvector HNSW cosine)
   and BM25, fused with Reciprocal Rank Fusion (k=60), then reranked. A query can only ever see the
   vendor's own agreement.
3. **BM25 in Python, not in Postgres.** Postgres `ts_rank` is not BM25 (no IDF saturation or length
   normalisation). ParadeDB `pg_search` is, but it is an extension most managed Postgres services
   (Neon, Render, Cloud SQL) do not offer. A contract has tens to a few hundred clauses, so a
   per-contract `rank_bm25` index, built on first use and cached, costs microseconds.
4. **Item codes are first-class.** The tokenizer keeps `CONS-SR` whole and also as `cons`, `sr`, and
   reranking adds a bonus when the query's item code appears in the clause. General-purpose
   embedding models and cross-encoders do not treat codes specially; in AP text they are the most
   reliable signal there is.
5. **Retrieval proposes, parsing verifies.** A clause only yields a rate if it literally says
   "shall charge <currency> <amount> per <unit> ... (<CODE>)". Among rate clauses for the item, the
   one with the latest effective date on or before the invoice date governs. Policy clauses
   (payment, quantities, duplicates, PO reference) are accepted only if they contain the expected
   terms. If nothing verifies, the rule raises `rate_not_found` or `policy_review`, so a retrieval
   miss sends the invoice to a person rather than clearing it.

## Measured (offline profile, golden set)

* Clause retrieval recall 0.978 (Ragas ID-based context recall). Every miss is a rate clause for a
  letter-style invoice whose lines the template parser could not extract, so no query was issued;
  on invoices with extracted lines recall is 1.000.
* Citation accuracy 1.000: every correct detection cites the governing clause, including the
  amendment cases.
* Precision is low (0.33) by design: top-5 per query gives the reasoner neighbouring clauses.

## Consequences

* The dense side is only as good as the embedding backend. CI uses a hash embedder (no model
  download), which makes the "hybrid" lexical twice over; the eval report records which backend
  produced its numbers.
* The cross-encoder (MiniLM via ONNX) is off on the 512 MB free tier; the lexical reranker plus the
  item-code bonus carries the golden set on its own.
