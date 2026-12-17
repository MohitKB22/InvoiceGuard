# Architecture

## Flow

```mermaid
flowchart LR
    subgraph In["Intake"]
        U[Upload<br/>POST /invoices] --> Q
        E[Email webhook<br/>POST /invoices/inbound-email] --> Q
        Q[(Postgres<br/>invoices + queue)]
    end

    Q -->|SKIP LOCKED claim| W[Worker / inline task]

    subgraph G["LangGraph agent (checkpointed in Postgres)"]
        direction TB
        S[screen<br/>injection screen + PII redaction] --> X[extract<br/>vLLM → Claude → template, by confidence]
        X --> C[fetch_context<br/>vendor, PO, earlier invoices]
        C --> R[retrieve_terms<br/>pgvector + BM25 → RRF → rerank]
        R --> K[compare<br/>rule engine + Claude second reader]
        K --> D{decide<br/>rules only}
        D -->|no flags| CL[clear]
        D -->|any flag| DR[draft<br/>dispute email + notify]
        DR --> H[[human_review<br/>interrupt]]
        H --> A[apply_decision]
    end

    W --> S
    CL -->|basis: rule_check| ERP[(ERP<br/>mock service)]
    A -->|basis: human| ERP
    H -.Slack / email.-> P((AP reviewer))
    P -->|POST /approvals/id| H

    R <--> V[(pgvector<br/>contract clauses)]
    C <-->|read-only| ERP
```

## Authority boundary

The agent reads, compares and drafts. It cannot pay or approve:

| Path to the ERP | Who triggers it | Basis recorded | Code |
|---|---|---|---|
| `clear` node posts the invoice | Rule engine found no flag | `rule_check` + rule-report hash | `app/agent/actions.py::auto_clear` |
| `apply_decision` posts or holds | A person (API or signed Slack click) | `human` + approver | `app/agent/actions.py::apply_human_decision` |
| Model tool calls | Claude | n/a: tools are read-only | `app/agent/tools.py` |

* The model's tools are built on `ReadOnlyERP`, which has no write methods. A test fails if any
  file other than `actions.py` calls `post_invoice` or `hold_invoice`.
* `decide` branches on the deterministic rule report. A model finding can add a flag (only if it
  cites a retrieved clause) but cannot remove one, so a model cannot clear an invoice.
* The ERP itself rejects a post without an approval basis of `rule_check` or `human`.

## Data stores

One Postgres (pgvector image locally, Neon or Cloud SQL in the cloud):

| Table | Purpose |
|---|---|
| `invoices` | Status, extraction, flags with evidence, checks, decision, draft. Doubles as the work queue. |
| `invoice_documents` | Original PDF bytes (kept out of list queries). |
| `audit_events` | Append-only: received, processed, erp_posted, human_* with actor and payload. |
| `contract_chunks` | One row per clause, `vector(384)` with an HNSW cosine index. |
| `checkpoint*` | LangGraph checkpoints, so a paused review survives restarts and can be resumed by any replica. |

## What runs where

| Concern | Local / CI | Docker compose | Render (free) |
|---|---|---|---|
| Storage | memory | Postgres + pgvector | Neon Postgres + pgvector |
| ERP | in-process mock | `erp-mock` service | `invoiceguard-erp` service |
| Processing | inline | queue + 2 workers | inline |
| Extraction | template parser | + vLLM (gpu profile) / Claude | Claude (if key) → template |
| Embeddings / rerank | hash / lexical | bge-small / MiniLM cross-encoder | bge-small / lexical |
| PII | regex | Presidio | Presidio |
| Tracing | off | Langfuse (if keys) | Langfuse (if keys) |
