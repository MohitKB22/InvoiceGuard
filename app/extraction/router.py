"""Confidence-based extraction router with fallback.

Tries extractors in configured order (default: vLLM -> Claude -> template
parser, skipping any that are not configured) and returns the first result
whose confidence clears the threshold. If none does, it returns the best result
marked ``low_confidence``; the agent then routes the invoice to a human rather
than guessing.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

from app.domain import ExtractionAttempt, ExtractionResult, InvoiceExtraction
from app.extraction.confidence import score
from app.observability import metrics
from app.observability.cost import current_ledger

log = logging.getLogger(__name__)


class Extractor(Protocol):
    name: str
    uses_model_text: bool  # True: gets redacted+sanitised text; False: raw text, local only

    def extract(self, text: str) -> InvoiceExtraction: ...


class ExtractionRouter:
    def __init__(self, extractors: list[Extractor], min_confidence: float = 0.85) -> None:
        if not extractors:
            raise ValueError("at least one extractor is required")
        self.extractors = extractors
        self.min_confidence = min_confidence

    @property
    def chain(self) -> list[str]:
        return [e.name for e in self.extractors]

    def extract(self, raw_text: str, model_text: str) -> ExtractionResult:
        attempts: list[ExtractionAttempt] = []
        best: tuple[float, dict[str, float], InvoiceExtraction, str] | None = None
        for ex in self.extractors:
            ledger = current_ledger()
            spent_before = ledger.cost_usd if ledger else 0.0
            t0 = time.perf_counter()
            try:
                inv = ex.extract(model_text if ex.uses_model_text else raw_text)
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000
                log.warning("extractor %s failed: %s", ex.name, exc.__class__.__name__)
                metrics.EXTRACTION_ATTEMPTS.labels(ex.name, "error").inc()
                attempts.append(ExtractionAttempt(extractor=ex.name, confidence=0.0, ok=False,
                                                  error=exc.__class__.__name__, latency_ms=ms))
                continue
            ms = (time.perf_counter() - t0) * 1000
            conf, parts = score(inv, raw_text)
            ok = conf >= self.min_confidence
            cost = (ledger.cost_usd - spent_before) if ledger else 0.0
            metrics.EXTRACTION_ATTEMPTS.labels(ex.name, "accepted" if ok else "low_confidence").inc()
            attempts.append(ExtractionAttempt(extractor=ex.name, confidence=conf, ok=ok, latency_ms=ms, cost_usd=cost))
            if best is None or conf > best[0]:
                best = (conf, parts, inv, ex.name)
            if ok:
                return ExtractionResult(invoice=inv, confidence=conf, confidence_breakdown=parts,
                                        extractor=ex.name, attempts=attempts)
        if best is None:
            return ExtractionResult(invoice=InvoiceExtraction(), confidence=0.0, extractor="none",
                                    attempts=attempts, low_confidence=True)
        conf, parts, inv, name = best
        return ExtractionResult(invoice=inv, confidence=conf, confidence_breakdown=parts, extractor=name,
                                attempts=attempts, low_confidence=True)
