"""Benchmark extraction: self-hosted small model on vLLM vs the Claude API.

    # on a GPU notebook, with vLLM serving on :8000 (see bench/vllm_colab.ipynb)
    python -m bench.run_bench --target vllm --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen2.5-3B-Instruct --n 40 --concurrency 1,4,8 --gpu-hourly-usd 0

    # API path
    ANTHROPIC_API_KEY=... python -m bench.run_bench --target anthropic --model claude-haiku-5-5 --n 40

    # baseline, no model
    python -m bench.run_bench --target rules --n 66

Each target sees exactly what production sends it: PII-redacted, injection-sanitised
text. Reports, per concurrency level: p50/p95 latency, invoices/s, output tokens/s,
schema-valid rate, field accuracy against the golden labels, and cost per invoice
(API: token pricing; vLLM: GPU $/hour divided by measured throughput).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.domain import HEADER_FIELDS
from app.extraction.pdf import pdf_to_text
from app.guardrails.injection import InjectionScreen
from app.guardrails.pii import RegexRedactor
from app.observability.cost import start_ledger
from evals.metrics import _eq

HERE = Path(__file__).resolve().parent


def build_extractor(args: argparse.Namespace) -> Any:
    if args.target == "rules":
        from app.extraction.rules_extractor import RulesExtractor

        return RulesExtractor()
    if args.target == "vllm":
        from app.extraction.llm_extractor import VLLMExtractor
        from app.integrations.llm import OpenAICompatibleLLM

        return VLLMExtractor(OpenAICompatibleLLM(args.base_url, os.getenv("VLLM_API_KEY", "EMPTY"), 120), args.model)
    from app.extraction.llm_extractor import AnthropicExtractor
    from app.integrations.llm import AnthropicLLM

    return AnthropicExtractor(AnthropicLLM(os.environ["ANTHROPIC_API_KEY"], str(HERE.parent / "app/observability/pricing.yaml")),
                              args.model)


def accuracy(got: dict[str, Any], exp: dict[str, Any]) -> tuple[int, int]:
    hits = total = 0
    for f in HEADER_FIELDS:
        hits += _eq(got.get(f), exp.get(f))
        total += 1
    gl = got.get("lines") or []
    for i, el in enumerate(exp["lines"]):
        g = gl[i] if i < len(gl) else {}
        for f in ("sku", "quantity", "unit_price", "amount"):
            hits += _eq(g.get(f), el.get(f))
            total += 1
    return hits, total


def one(extractor: Any, item: dict[str, Any]) -> dict[str, Any]:
    ledger = start_ledger()
    t0 = time.perf_counter()
    try:
        inv = extractor.extract(item["text"] if extractor.uses_model_text else item["raw"])
        ok, got = True, inv.model_dump(mode="json")
    except Exception as exc:  # schema failures and timeouts count against the target
        ok, got = False, {"error": exc.__class__.__name__}
    ms = (time.perf_counter() - t0) * 1000
    h, t = accuracy(got, item["fields"]) if ok else (0, 1)
    return {"ok": ok, "ms": ms, "hits": h, "total": t, "cost": ledger.cost_usd,
            "out_tokens": ledger.tokens["output"], "in_tokens": ledger.tokens["input"]}


def run_level(extractor: Any, items: list[dict[str, Any]], conc: int, gpu_hourly: float, target: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        rows = list(pool.map(lambda it: one(extractor, it), items))
    wall = time.perf_counter() - t0
    lat = sorted(r["ms"] for r in rows)
    throughput = len(rows) / wall
    if target == "vllm":
        cost = gpu_hourly / 3600 / throughput if throughput else None
    else:
        cost = sum(r["cost"] for r in rows) / len(rows)
    return {
        "concurrency": conc,
        "n": len(rows),
        "latency_ms_p50": round(statistics.median(lat), 1),
        "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1),
        "invoices_per_s": round(throughput, 3),
        "output_tokens_per_s": round(sum(r["out_tokens"] for r in rows) / wall, 1),
        "schema_valid_rate": round(sum(r["ok"] for r in rows) / len(rows), 4),
        "field_accuracy": round(sum(r["hits"] for r in rows) / max(1, sum(r["total"] for r in rows)), 4),
        "cost_usd_per_invoice": round(cost, 6) if cost is not None else None,
        "mean_input_tokens": round(statistics.mean(r["in_tokens"] for r in rows), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["vllm", "anthropic", "rules"], required=True)
    ap.add_argument("--base-url", default=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--gpu-hourly-usd", type=float, default=0.0,
                    help="GPU price used to cost the vLLM path (0 for a free notebook; pass a cloud price to compare)")
    ap.add_argument("--golden", type=Path, default=HERE.parent / "data" / "golden")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args(argv)
    args.model = args.model or {"vllm": "Qwen/Qwen2.5-3B-Instruct", "anthropic": "claude-haiku-5-5", "rules": "template"}[args.target]

    labels = [json.loads(x) for x in (args.golden / "labels.jsonl").read_text().splitlines()][: args.n]
    redactor, screen = RegexRedactor(), InjectionScreen()
    items = []
    for row in labels:
        raw = pdf_to_text((args.golden / row["file"]).read_bytes())
        items.append({"raw": raw, "text": screen.sanitise(redactor.redact(raw).text), "fields": row["fields"]})

    extractor = build_extractor(args)
    one(extractor, items[0])  # warm-up (model load, connection pool)
    levels = [run_level(extractor, items, int(c), args.gpu_hourly_usd, args.target) for c in args.concurrency.split(",")]
    result = {"target": args.target, "model": args.model, "gpu_hourly_usd": args.gpu_hourly_usd,
              "measured_at": datetime.now(UTC).isoformat(), "levels": levels}

    args.out.mkdir(parents=True, exist_ok=True)
    slug = f"{args.target}-{args.model.replace('/', '_')}"
    (args.out / f"{slug}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"\n### {args.target} / {args.model}\n")
    print("| Concurrency | p50 ms | p95 ms | Invoices/s | Out tok/s | Schema-valid | Field accuracy | USD/invoice |")
    print("|---|---|---|---|---|---|---|---|")
    for lv in levels:
        print(f"| {lv['concurrency']} | {lv['latency_ms_p50']} | {lv['latency_ms_p95']} | {lv['invoices_per_s']} | "
              f"{lv['output_tokens_per_s']} | {lv['schema_valid_rate']} | {lv['field_accuracy']} | {lv['cost_usd_per_invoice']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
