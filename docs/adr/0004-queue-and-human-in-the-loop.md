# ADR 0004: Postgres as the queue, LangGraph checkpoints for the human pause

**Status:** accepted · **Date:** 2026-12-16

## Decision

* **Queue:** the `invoices` table is the queue. Workers claim with
  `SELECT ... FOR UPDATE SKIP LOCKED`, retry with exponential backoff up to `WORKER_MAX_ATTEMPTS`,
  then mark the invoice `failed` for a person (`POST /invoices/{id}/reprocess`). No broker to run,
  and the queue is transactionally consistent with invoice state.
* **Human pause:** the graph calls LangGraph `interrupt()` in `human_review`. The thread id is the
  invoice id and checkpoints live in Postgres (`PostgresSaver`), so a review started by one replica
  can be resumed by any other after a restart (covered by `test_review_survives_a_process_restart`).
* **Idempotency vs duplicates:** an `Idempotency-Key` header dedupes client retries (same record
  returned). A vendor sending the same PDF again is not a retry; it is a duplicate submission and
  gets flagged under the contract's duplicate clause.
* **Crash safety on ERP writes:** the ERP reference embeds the invoice id. If a worker dies after
  posting but before saving, the retry finds its own post (409 → lookup by reference) instead of
  double-posting, and the duplicate check ignores the invoice's own earlier write.

## Trade-offs

* Postgres polling adds up to `WORKER_POLL_INTERVAL_S` of latency; `LISTEN/NOTIFY` would remove it.
* Render's free plan has no background workers, so the hosted demo processes inline (FastAPI
  background task). Compose runs the queue with two worker replicas.
* Schema is created with `create_all`. Before the second schema change, switch to Alembic.
