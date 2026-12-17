"""Per-invoice cost and token accounting.

A ``CostLedger`` is bound to the current context while an invoice is processed;
every model call adds its usage to it and to the Prometheus counters.
"""

from __future__ import annotations

import contextvars
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from app.observability import metrics

log = logging.getLogger(__name__)


@lru_cache
def load_pricing(path: str) -> dict[str, dict[str, float]]:
    p = Path(path)
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def price_call(model: str, input_tokens: int, output_tokens: int, pricing_path: str) -> float:
    table = load_pricing(pricing_path)
    rates = table.get(model)
    if rates is None:
        # tolerate dated / suffixed ids like claude-sonnet-5-5-20260928
        rates = next((v for k, v in table.items() if model.startswith(k)), None)
    if rates is None:
        log.warning("no price for model %s; costing at 0", model)
        return 0.0
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


@dataclass
class LLMUsage:
    model: str
    purpose: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


@dataclass
class CostLedger:
    calls: list[LLMUsage] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return round(sum(c.cost_usd for c in self.calls), 6)

    @property
    def tokens(self) -> dict[str, int]:
        return {
            "input": sum(c.input_tokens for c in self.calls),
            "output": sum(c.output_tokens for c in self.calls),
        }


_ledger: contextvars.ContextVar[CostLedger | None] = contextvars.ContextVar("ig_ledger", default=None)


def start_ledger() -> CostLedger:
    ledger = CostLedger()
    _ledger.set(ledger)
    return ledger


def current_ledger() -> CostLedger | None:
    return _ledger.get()


def record(usage: LLMUsage) -> None:
    metrics.LLM_TOKENS.labels(usage.model, usage.purpose, "input").inc(usage.input_tokens)
    metrics.LLM_TOKENS.labels(usage.model, usage.purpose, "output").inc(usage.output_tokens)
    metrics.LLM_COST.labels(usage.model, usage.purpose).inc(usage.cost_usd)
    ledger = _ledger.get()
    if ledger is not None:
        ledger.calls.append(usage)
