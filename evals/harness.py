"""Run the full pipeline over a labelled set, sequentially in arrival order.

Each run gets a fresh in-memory repository and a fresh ERP seeded from the
set's own ``erp_seed.json``, so duplicate and PO-balance checks see exactly the
history the labels assume.

Profiles:
  offline  template extraction, hash embeddings, lexical rerank, regex PII,
           heuristic reasoner, template drafts. Deterministic, free; CI default.
  llm      whatever the environment configures (VLLM_BASE_URL, ANTHROPIC_API_KEY,
           fastembed, Presidio). Costs money; run on demand.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import Settings
from app.container import Services, build_services
from app.db.repository import InvoiceRecord


@dataclass
class InvoiceRun:
    label: dict[str, Any]
    record: InvoiceRecord
    wall_ms: float


def load_labels(golden: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (golden / "labels.jsonl").read_text().splitlines() if line.strip()]


def eval_settings(profile: str, golden: Path) -> Settings:
    common = dict(database_url=None, erp_base_url=None, erp_seed_path=golden / "erp_seed.json",
                  contracts_dir=golden / "contracts", log_json=False, log_level="WARNING", app_env="test",
                  notify_backend="log", index_on_startup=True)
    if profile == "offline":
        return Settings(**common, anthropic_api_key=None, vllm_base_url=None, embedding_backend="hash",
                        reranker_backend="lexical", pii_backend="regex", langfuse_public_key=None,
                        langfuse_secret_key=None)
    if profile == "llm":
        if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("VLLM_BASE_URL")):
            raise SystemExit("profile 'llm' needs ANTHROPIC_API_KEY and/or VLLM_BASE_URL")
        return Settings(**common)
    raise SystemExit(f"unknown profile {profile}")


def run_set(golden: Path, profile: str = "offline", limit: int | None = None,
            services: Services | None = None) -> tuple[list[InvoiceRun], Services]:
    labels = load_labels(golden)[:limit] if limit else load_labels(golden)
    svc = services or build_services(eval_settings(profile, golden))
    runs = []
    for row in labels:
        content = (golden / row["file"]).read_bytes()
        rec, _ = svc.processor.submit(content, filename=row["file"], source="eval", idempotency_key=None, queued=False)
        t0 = time.perf_counter()
        try:
            out = svc.processor.process(rec.id)
        except Exception as exc:  # a crash is a result too; it must show up in the report
            svc.processor.fail(rec.id, exc, retry_in_s=None)
            out = svc.repo.get(rec.id)
        runs.append(InvoiceRun(label=row, record=out, wall_ms=(time.perf_counter() - t0) * 1000))
    return runs, svc
