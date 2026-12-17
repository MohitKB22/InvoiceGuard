# ADR 0001: Model choice and routing

**Status:** accepted · **Date:** 2026-12-16

## Context

Three jobs need language understanding: pulling fields out of invoices, reviewing the comparison for
problems the rules cannot see, and drafting dispute emails. They differ in volume and in what an
error costs. Extraction runs on every invoice; comparison reasoning and drafting run on the
minority that are exceptions.

## Decision

| Job | Primary | Fallback | Why |
|---|---|---|---|
| Extraction | Small open model (Qwen2.5-3B-Instruct) on vLLM | Claude Haiku 5.5, then the template parser | High volume, narrow task, structured output. A 3B model with JSON-schema constrained decoding is a good fit, and self-hosting keeps invoice text on the customer's hardware if they want that. |
| Comparison reasoning | Claude Sonnet 5.5 | Deterministic summary | Low volume, needs judgment over contract language, tool use and reliable citations. |
| Dispute drafts | Claude Sonnet 5.5 | Template draft | Tone matters; every draft is checked and replaced by the template if it fails. |

**The router is confidence-based, and confidence does not come from the model.** Log-probabilities
are not comparable across a template parser, a vLLM model and an API model, so every extractor is
held to the same checks: required fields present, line maths, totals maths, plausible dates, and
provenance (the invoice number, PO number, GSTIN and total must appear in the document text). The
first extractor to reach `EXTRACTION_MIN_CONFIDENCE` (0.85) wins; if none does, the best result is
kept, flagged `low_extraction_confidence`, and a person checks it.

**Default order is vLLM → Claude → template**, matching the brief. `EXTRACTION_CHAIN=rules,vllm,anthropic`
is the cost-optimised alternative: the template parser reads the customer's known layouts exactly
(1.000 field accuracy on classic and modern layouts in the golden set) at zero cost, and models
only see what it cannot read. That is the configuration I would recommend to the customer once the
benchmark confirms the open model's accuracy on their unknown layouts.

## Consequences

* The deployed demo (Render, no GPU) runs the API path; the vLLM path is benchmarked and documented
  (`bench/`). Its numbers are not quoted until measured on the target GPU.
* Prices live in `app/observability/pricing.yaml`; cost per invoice is measured, not estimated.
* Model IDs are settings (`REASONING_MODEL`, `DRAFTING_MODEL`, `EXTRACTION_API_MODEL`, `VLLM_MODEL`).

## Alternatives considered

* **Claude for everything.** Simplest and most accurate, but extraction volume dominates cost and
  some customers will not send supplier bank pages to an external API even after redaction.
* **Fine-tuned extractor.** Worth it after a few thousand labelled customer invoices exist; the
  golden-set tooling here is the start of that dataset.
