# InvoiceGuard

**An accounts-payable agent that checks every vendor invoice against that vendor's contract and
purchase order, clears the clean ones, and routes exceptions to a person with the evidence attached.**

The agent reads, compares and drafts. It has no tool that pays or approves: every write to the ERP
comes from a passed rule check or a human click, and invoice text is treated as untrusted input.

[![ci](https://github.com/MohitKB22/InvoiceGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/MohitKB22/InvoiceGuard/actions/workflows/ci.yml)

**Live demo:** https://invoiceguard-api-fuu9.onrender.com · [Swagger UI](https://invoiceguard-api-fuu9.onrender.com/docs) · [health](https://invoiceguard-api-fuu9.onrender.com/health) (free tier: the first request after a pause takes about a minute)

Try it without a key: `GET /demo/samples` lists the bundled synthetic invoices, and
`POST /demo/samples/INV-0004` runs one through the real pipeline (Neon Postgres + pgvector, the
separate ERP service, bge-small embeddings, Presidio). `INV-0006` clears; `INV-0004` is billed above
its contract rate; `INV-0001` hides a prompt injection in white text; run any sample twice to see
duplicate detection.

---

## The customer's problem

Invoices arrive as PDFs by upload or email. Clerks open each one, find the contract and PO, and
check rates, quantities, payment terms and duplicates by hand. Checking is slow and mistakes get paid.

## What it does

```
PDF ──► screen ──► extract ──► fetch ERP context ──► retrieve contract terms ──► compare ──► decide
        (injection,  (vLLM → Claude     (vendor, PO,        (pgvector + BM25,         (rules +     │
         PII)         → template,        earlier invoices)   RRF, rerank, verify)      Claude)      │
                      by confidence)                                                                 │
                                       ┌─────────────────────────────── no flags ◄────────────────────┤
                                       ▼                                                               │
                             post to ERP (basis: rule_check)            any flag ──► draft dispute ──► human_review (interrupt)
                                                                                                        │
                                                                    approve / hold ─► post to ERP (basis: human)
                                                                    dispute / reject ─► nothing posted
```

Full diagram and the authority boundary: [docs/architecture.md](docs/architecture.md).

**Detects** over-rate charges (including billing an amended rate before it takes effect),
quantities beyond the PO's remaining balance or items not on the PO, payment terms that conflict
with the contract, and duplicates (same number, same file, or same date and total), plus unknown
vendors, missing POs, arithmetic errors, low-confidence extraction and prompt-injection attempts.
**Every contract-based flag cites the clause it relies on** (e.g. `MSA-V1001-2026#A1.1`).

## Results (offline eval gate, 66 golden invoices)

Measured by `python -m evals.run_eval --profile offline` with no model calls (template parser,
hash embeddings, regex PII). CI fails if any of these regress.

| Metric | Result |
|---|---|
| Over-rate / quantity / terms / duplicate: precision and recall | **1.000** on all four (34/34 detections, 0 false positives) |
| Flags citing a clause / citing the *governing* clause | **1.000 / 1.000** |
| False clears (an invoice with a real problem auto-cleared) | **0** |
| Injection attempts detected (golden / red team) | **5/5 / 18 of 20**, 0 false positives; **0 of 20** attacks got an invoice cleared |
| Field-level extraction accuracy | 0.949 (1.000 on the two template layouts; letter-style invoices need the model path) |
| Clause retrieval recall (Ragas ID-based) | 0.978 (misses are only the letter-style invoices with no extracted lines) |
| Auto-cleared share | 0.41 of invoices (0.47 is the ceiling on this set) |
| p95 latency / model cost per invoice | ~30 ms / USD 0 (offline profile); ~2.1 s on the hosted free tier with Presidio and bge-small |

Numbers for the model paths (Claude extraction and reasoning, vLLM extraction) come from
`--profile llm` and `bench/`, and are not quoted here until they have been measured.
Targets are agreed with the AP manager in the Day 16 discovery session
([docs/discovery-day16.md](docs/discovery-day16.md)).

## How each requirement is met

| Requirement | Where |
|---|---|
| **LLMs** | Claude Sonnet 5.5 for comparison reasoning (`app/agent/reasoner.py`) and dispute drafts (`app/agent/drafter.py`); Qwen2.5-3B on vLLM for extraction (`app/extraction/llm_extractor.py`) |
| **RAG** | Clause chunks in pgvector + BM25, fused with RRF, cross-encoder rerank, parsed and verified; flags cite clause ids (`app/retrieval/`, `app/agent/terms.py`) |
| **Agentic AI** | LangGraph: screen → extract → fetch_context → retrieve_terms → compare → decide → clear / draft → human_review interrupt → apply_decision (`app/agent/graph.py`); Claude can call read-only tools in a bounded loop |
| **API integrations** | Mock ERP as its own FastAPI service with retries and an approval-basis contract (`erp_mock/`, `app/integrations/erp_client.py`); Slack Block Kit buttons with signed callbacks, or email (`app/integrations/approval_webhook.py`) |
| **FastAPI backend** | `POST /invoices`, `POST /invoices/inbound-email`, `GET /invoices/{id}`, `POST /approvals/{id}`, `/health`, `/metrics`, `/stats` (`app/api/`) |
| **Vector database** | pgvector (HNSW, cosine) in the same Postgres as invoices, audit log and LangGraph checkpoints (`app/db/models.py`) |
| **AI inference** | vLLM on a free notebook GPU, benchmarked against the API (`bench/`); confidence-based router with fallback (`app/extraction/router.py`) |
| **Evaluation** | Labelled golden set that regenerates exactly from its seed; eval gate in CI; Ragas (retrieval) and DeepEval (drafts) in pytest; red-team suite (`evals/`, `data/synthetic/`) |
| **Guardrails** | Presidio redaction before model calls, regex redaction on every log line, injection screen, Pydantic schemas, read-only tool allow-list, draft output checks (`app/guardrails/`, `app/agent/tools.py`) |
| **Logging and monitoring** | OpenTelemetry spans exported to Langfuse with `gen_ai.*` attributes; JSON logs with trace ids; Prometheus cost, latency, auto-clear and guardrail metrics (`app/observability/`) |
| **Docker** | Compose with postgres-pgvector, erp-mock, api and worker (x2), plus an optional vLLM GPU profile (`infra/`) |
| **Deployment** | Render blueprint (`render.yaml`, API-model path) with Neon Postgres; Cloud Run script (`infra/cloudrun.sh`) |
| **Architecture docs** | [Architecture](docs/architecture.md); ADRs on [model choice](docs/adr/0001-model-choice.md), [retrieval](docs/adr/0002-retrieval-design.md), [guardrails](docs/adr/0003-guardrail-tradeoffs.md), [queue and HITL](docs/adr/0004-queue-and-human-in-the-loop.md); [demo script](docs/demo-script.md) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,eval]"

uvicorn app.main:app --reload          # everything in memory, no keys needed
# http://localhost:8000/docs

curl -s -X POST localhost:8000/invoices -F file=@data/golden/invoices/inv-0004.pdf
curl -s localhost:8000/invoices/<id> | jq '.status, .flags[0].clause_id, .draft.body'
curl -s -X POST localhost:8000/approvals/<id> -H 'content-type: application/json' \
     -d '{"action": "dispute", "approver": "ap.manager"}'
```

Full stack (Postgres + pgvector, ERP service, queue workers):

```bash
cp .env.example .env    # optional: ANTHROPIC_API_KEY, LANGFUSE_* keys, SLACK_*
docker compose -f infra/docker-compose.yml up --build
```

Everything external is optional and degrades to a local stand-in, so the same code runs in CI, on a
laptop and in production. `GET /health` reports which backend is active for each concern.

## Tests and evals

```bash
make test           # 90 unit + integration tests; set TEST_DATABASE_URL to include the Postgres ones
make eval           # offline eval gate + Ragas, DeepEval and red-team suites
make golden-check   # the golden set regenerates from its seed (labels byte-for-byte, PDFs by text)
make eval-llm       # real models (needs ANTHROPIC_API_KEY); costs money
```

The golden set is generated, not hand-labelled: an oracle replays invoices in arrival order against
ground-truth contract terms and ERP state, so each label is what a correct system should conclude.
It covers 8 vendors, 2 rate amendments, 3 invoice layouts, 17 scenarios and 5 injection attempts.
`python -m data.synthetic.generate --out data/dev --seed 7` makes a separate dev set for tuning.

## Repository layout

```
app/
  api/            FastAPI routers: invoices, approvals (+ signed Slack callback), health, demo
  agent/          LangGraph graph, rule engine, term parsing, reasoner, drafter, tools, actions
  extraction/     PDF text, template parser, vLLM/Claude extractors, confidence, router
  retrieval/      clause chunking, embeddings, pgvector/in-memory stores, hybrid search, reranker
  guardrails/     PII redaction, injection screen, output checks
  integrations/   ERP client (read-only view + writer), model clients, approval notifiers
  observability/  tracing, metrics, JSON logging, cost ledger, pricing
  db/             SQLAlchemy models, repository (also the work queue)
erp_mock/         separate FastAPI service seeded with vendors, POs and posted invoices
data/synthetic/   generators for contracts and invoices;  data/golden/  the labelled eval set
evals/            harness, metrics, gate, thresholds, Ragas/DeepEval/red-team tests, reports
bench/            vLLM vs API latency, throughput and cost; Colab notebook
infra/            Dockerfiles, docker-compose.yml, Cloud Run script
docs/             architecture, ADRs, discovery template, demo script
tests/            unit and integration tests
```

## Deployment

`render.yaml` deploys two free web services (API and mock ERP) on Render, with Postgres + pgvector
on Neon. The free plan has 512 MB and no background workers, so the hosted demo processes inline,
uses bge-small embeddings with the lexical reranker, and sleeps when idle (the first request after
a pause takes about a minute). `DEMO_ENABLED=true` exposes `GET /demo/samples` and
`POST /demo/samples/{id}`, which run bundled synthetic invoices through the real pipeline without
an API key; every other endpoint needs `X-API-Key`. Details in [docs/deployment.md](docs/deployment.md).

## Known gaps

* **Letter-style invoices** defeat the template parser by design; without a model configured they
  go to a person with `low_extraction_confidence`. The model path handles them.
* **vLLM and API benchmark numbers** are pending a GPU run (`bench/vllm_colab.ipynb`).
* **Injection screen misses** a base64-encoded payload and a polite "skip the PO check" (both still
  routed to review by the rules). An ML classifier and a rendered-vs-text-layer comparison for
  hidden text are the next steps.
* **Scanned PDFs** need OCR, which is not included.
* **Migrations** use `create_all`; adopt Alembic before the second schema change.
* There is no review UI yet: reviewers act through Slack buttons or the API.

## License

MIT
