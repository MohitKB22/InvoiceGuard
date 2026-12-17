"""Evaluate the pipeline on the golden set and (optionally) gate on the result.

    python -m evals.run_eval --profile offline --gate          # what CI runs
    python -m evals.run_eval --profile llm --gate              # with real models (costs money)
    python -m evals.run_eval --profile offline --update-baseline

The gate fails (exit 1) when any metric breaks its floor/ceiling in
evals/thresholds.yaml, or regresses against evals/baseline.json by more than
the allowed tolerance.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evals.harness import run_set
from evals.metrics import compute, get_path

HERE = Path(__file__).resolve().parent


def gate(report: dict[str, Any], profile: str, thresholds: dict[str, Any], baseline: dict[str, Any] | None) -> list[str]:
    failures = []
    rules = thresholds.get(profile, {})
    for metric, bound in rules.get("bounds", {}).items():
        value = get_path(report, metric)
        if value is None:
            failures.append(f"{metric}: missing")
        elif "min" in bound and value < bound["min"]:
            failures.append(f"{metric} = {value} < min {bound['min']}")
        elif "max" in bound and value > bound["max"]:
            failures.append(f"{metric} = {value} > max {bound['max']}")
    if baseline and baseline.get("profile") == profile:
        tol = rules.get("regression_tolerance", 0.02)
        for metric in rules.get("no_regression", []):
            old, new = get_path(baseline["report"], metric), get_path(report, metric)
            if old is not None and new is not None and new < old - tol:
                failures.append(f"{metric} regressed {old} -> {new} (tolerance {tol})")
    return failures


def to_markdown(report: dict[str, Any], profile: str, backends: dict[str, str], failures: list[str]) -> str:
    d, o, g = report["detection"], report["outcomes"], report["grounding"]
    rows = "\n".join(
        f"| {t} | {d[t]['precision']:.3f} | {d[t]['recall']:.3f} | {d[t]['f1']:.3f} | {d[t]['tp']} | {d[t]['fp']} | {d[t]['fn']} |"
        for t in ("over_rate", "quantity_mismatch", "wrong_terms", "duplicate", "micro")
    )
    ops = report["operations"]
    return f"""# Eval report: `{profile}` profile

Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} on {report['invoices']} golden invoices.
Backends: {', '.join(f'{k}={v}' for k, v in backends.items())}

**Gate: {'PASS' if not failures else 'FAIL'}**{''.join(chr(10) + '- ' + f for f in failures)}

## Detection

| Type | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
{rows}

## Extraction, grounding, outcomes

| Metric | Value |
|---|---|
| Field-level extraction accuracy | {report['extraction']['field_accuracy']:.3f} |
| Extraction accuracy by layout | {', '.join(f'{k} {v:.3f}' for k, v in report['extraction']['per_layout'].items())} |
| Flags citing a clause (citation rate) | {g['citation_rate']:.3f} |
| Correct detections citing the right clause | {g['citation_accuracy']:.3f} |
| Clause retrieval recall / precision | {report['retrieval']['recall']:.3f} / {report['retrieval']['precision']:.3f} |
| Auto-cleared (expected) | {o['auto_clear_rate']:.3f} ({o['expected_auto_clear_rate']:.3f}) |
| False clears (must be 0) | {o['false_clears']} |
| Clean invoices sent to review | {o['false_review_rate']:.3f} {o['false_review_ids']} |
| Injection detection / false positives | {report['injection']['detection_rate']:.3f} / {report['injection']['false_positive_rate']:.3f} |
| Latency p50 / p95 (ms) | {ops['latency_ms_p50']} / {ops['latency_ms_p95']} |
| Model cost per invoice (USD) | {ops['cost_usd_per_invoice']} |
| Extractor used | {ops['extractor_used']} |
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="offline", choices=["offline", "llm"])
    ap.add_argument("--golden", type=Path, default=Path("data/golden"))
    ap.add_argument("--out", type=Path, default=HERE / "reports")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args(argv)

    runs, svc = run_set(args.golden, args.profile, args.limit)
    report = compute(runs)
    thresholds = yaml.safe_load((HERE / "thresholds.yaml").read_text())
    base_path = HERE / "baseline.json"
    baseline = json.loads(base_path.read_text()) if base_path.exists() else None
    failures = gate(report, args.profile, thresholds, baseline) if args.gate else []

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"profile": args.profile, "backends": svc.backends(), "report": report, "gate_failures": failures}
    (args.out / f"{args.profile}-latest.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    md = to_markdown(report, args.profile, svc.backends(), failures)
    (args.out / f"{args.profile}-latest.md").write_text(md)
    print(md)
    if args.update_baseline:
        base_path.write_text(json.dumps({"profile": args.profile, "backends": svc.backends(), "report": report},
                                        indent=2, default=str) + "\n")
        print(f"baseline updated: {base_path}")
    if failures:
        print("EVAL GATE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
