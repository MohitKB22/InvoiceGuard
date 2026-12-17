# Extraction benchmark: vLLM (self-hosted) vs Claude API

The question this answers for the customer: *is a small open model on our own GPU good enough
and cheap enough to be the primary extractor, with the API as fallback?*

## How to run

| Target | Where | Command |
|---|---|---|
| vLLM, Qwen2.5-3B-Instruct | Colab/Kaggle T4 | open [`vllm_colab.ipynb`](vllm_colab.ipynb), run all |
| Claude API (Haiku 5.5) | anywhere | `ANTHROPIC_API_KEY=... python -m bench.run_bench --target anthropic --n 40` |
| Template parser (baseline) | anywhere | `python -m bench.run_bench --target rules --n 66` |

All targets get the text production sends them (PII-redacted, injection-sanitised) and are scored
with the same field-level accuracy as the eval suite. Results land in `bench/results/*.json`.

**Cost model.** API cost is token usage x the prices in `app/observability/pricing.yaml`.
vLLM cost is GPU $/hour / measured invoices per hour, passed as `--gpu-hourly-usd`
(0 on a free notebook; pass a cloud GPU price to compare like for like).

## Results

Measured in this repo so far (CPU, no model):

| Target | Concurrency | p50 ms | p95 ms | Invoices/s | Field accuracy | USD/invoice |
|---|---|---|---|---|---|---|
| Template parser | 1 | 0.1 | 0.1 | ~6,000 | 0.949 (1.000 classic/modern, 0.167 letter-style) | 0 |

**vLLM and Claude API rows: not yet measured.** Run the notebook (vLLM) and the API command, then
paste the printed tables here. Do not quote throughput or cost numbers for these paths until
they have been measured on the target hardware.

<!-- paste bench tables below this line -->

## Reading the results

* **Router threshold.** Pick `EXTRACTION_MIN_CONFIDENCE` so that the open model's accepted share is
  high while the eval's field accuracy on accepted invoices stays above target. Invoices below the
  threshold fall back to the API, so the blended cost is
  `share_vllm x cost_vllm + share_api x cost_api`.
* **Concurrency.** vLLM's continuous batching should raise invoices/s with concurrency at a modest
  p95 cost; the API's throughput is bounded by rate limits rather than hardware.
* **Deployment.** The Render deployment uses the API path (no GPU). The vLLM path is the
  documented option for a customer who wants extraction on their own hardware or network.
