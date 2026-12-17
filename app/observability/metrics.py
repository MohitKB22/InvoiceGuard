"""Prometheus metrics. Scraped from GET /metrics.

Useful PromQL:
  auto-clear share   sum(rate(ig_invoices_total{outcome="auto_cleared"}[1h])) / sum(rate(ig_invoices_total[1h]))
  p95 latency        histogram_quantile(0.95, sum by (le) (rate(ig_invoice_seconds_bucket[1h])))
  cost per invoice   sum(rate(ig_invoice_cost_usd_sum[1h])) / sum(rate(ig_invoice_cost_usd_count[1h]))
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

INVOICES = Counter("ig_invoices_total", "Invoices processed, by outcome", ["outcome"])
FLAGS = Counter("ig_flags_total", "Flags raised, by type and origin", ["type", "origin"])
INVOICE_SECONDS = Histogram(
    "ig_invoice_seconds",
    "End-to-end processing time per invoice (upload to decision)",
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120),
)
STAGE_SECONDS = Histogram(
    "ig_stage_seconds", "Time per graph node", ["stage"], buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5, 15, 60)
)
INVOICE_COST = Histogram(
    "ig_invoice_cost_usd",
    "Model spend per invoice",
    buckets=(0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
LLM_TOKENS = Counter("ig_llm_tokens_total", "Model tokens", ["model", "purpose", "direction"])
LLM_COST = Counter("ig_llm_cost_usd_total", "Model spend", ["model", "purpose"])
LLM_ERRORS = Counter("ig_llm_errors_total", "Model call failures", ["model", "purpose"])
EXTRACTION_ATTEMPTS = Counter(
    "ig_extraction_attempts_total", "Extraction attempts by extractor and result", ["extractor", "result"]
)
TOOL_CALLS = Counter("ig_tool_calls_total", "Agent tool calls", ["tool", "allowed"])
INJECTION_DETECTED = Counter("ig_injection_detected_total", "Invoices flagged by the injection screen")
GUARDRAIL_VIOLATIONS = Counter("ig_guardrail_violations_total", "Output-check violations", ["check"])
HUMAN_DECISIONS = Counter("ig_human_decisions_total", "Reviewer decisions", ["action"])
ERP_WRITES = Counter("ig_erp_writes_total", "Writes to the ERP by approval basis", ["basis", "kind"])
