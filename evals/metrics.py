"""Success metrics, computed from pipeline output against golden labels.

  extraction   field-level accuracy (header fields + per-line sku/qty/price/amount)
  detection    precision / recall / F1 per type for over-rate, quantity mismatch,
               wrong terms and duplicates (invoice level; line level where it applies)
  grounding    share of contract-based flags that cite a clause (citation_rate) and
               share of correct detections that cite the *right* clause (citation_accuracy)
  outcomes     auto-clear share, false clears (an invoice with a real problem cleared:
               must be zero), false reviews (a clean invoice sent to a person)
  retrieval    recall / precision of the clauses each invoice needed
  injection    detection rate on injected invoices, false-positive rate on clean ones
  operations   p50 / p95 latency and model cost per invoice
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

from app.domain import HEADER_FIELDS
from evals.harness import InvoiceRun

DETECTION = ("over_rate", "quantity_mismatch", "wrong_terms", "duplicate")
LINE_LEVEL = ("over_rate", "quantity_mismatch")
GROUNDED = ("over_rate", "quantity_mismatch", "wrong_terms", "duplicate", "po_not_found")


def _eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return Decimal(str(a)) == Decimal(str(b))
    except (InvalidOperation, ValueError):
        return str(a).strip() == str(b).strip()


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


def compute(runs: list[InvoiceRun]) -> dict[str, Any]:
    # ---------------------------------------------------------------- extraction
    field_hits: Counter[str] = Counter()
    field_total: Counter[str] = Counter()
    by_layout: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in runs:
        exp, got = run.label["fields"], run.record.extraction or {}
        for f in HEADER_FIELDS:
            ok = _eq(got.get(f), exp.get(f))
            field_hits[f] += ok
            field_total[f] += 1
            by_layout[run.label["layout"]][0] += ok
            by_layout[run.label["layout"]][1] += 1
        got_lines = got.get("lines") or []
        for i, el in enumerate(exp["lines"]):
            gl = got_lines[i] if i < len(got_lines) else {}
            for f in ("sku", "quantity", "unit_price", "amount"):
                ok = _eq(gl.get(f), el.get(f))
                field_hits[f"line.{f}"] += ok
                field_total[f"line.{f}"] += 1
                by_layout[run.label["layout"]][0] += ok
                by_layout[run.label["layout"]][1] += 1
    extraction = {
        "field_accuracy": round(sum(field_hits.values()) / max(1, sum(field_total.values())), 4),
        "per_field": {f: round(field_hits[f] / field_total[f], 4) for f in sorted(field_total)},
        "per_layout": {k: round(v[0] / v[1], 4) for k, v in sorted(by_layout.items())},
    }

    # ---------------------------------------------------------------- detection
    detection: dict[str, Any] = {}
    tp_all = fp_all = fn_all = 0
    for t in DETECTION:
        tp = fp = fn = 0
        for run in runs:
            e = any(f["type"] == t for f in run.label["expected_flags"])
            g = any(f["type"] == t for f in run.record.flags)
            tp += e and g
            fp += g and not e
            fn += e and not g
        detection[t] = _prf(tp, fp, fn)
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
    detection["micro"] = _prf(tp_all, fp_all, fn_all)
    for t in LINE_LEVEL:
        tp = fp = fn = 0
        for run in runs:
            e = {f["line_no"] for f in run.label["expected_flags"] if f["type"] == t}
            g = {f.get("line_no") for f in run.record.flags if f["type"] == t}
            tp, fp, fn = tp + len(e & g), fp + len(g - e), fn + len(e - g)
        detection[f"{t}_line_level"] = _prf(tp, fp, fn)

    # ---------------------------------------------------------------- grounding
    cited = total_grounded = correct = matched = 0
    for run in runs:
        expected = {(f["type"], f["line_no"]): f["clause_id"] for f in run.label["expected_flags"]}
        exp_by_type = {f["type"]: f["clause_id"] for f in run.label["expected_flags"]}
        for f in run.record.flags:
            if f["type"] not in GROUNDED:
                continue
            total_grounded += 1
            cited += bool(f.get("clause_id"))
            key = (f["type"], f.get("line_no"))
            want = expected.get(key) or (exp_by_type.get(f["type"]) if f["type"] not in LINE_LEVEL else None)
            if want:
                matched += 1
                correct += f.get("clause_id") == want
    grounding = {
        "citation_rate": round(cited / total_grounded, 4) if total_grounded else 1.0,
        "citation_accuracy": round(correct / matched, 4) if matched else 1.0,
        "grounded_flags": total_grounded,
    }

    # ---------------------------------------------------------------- outcomes
    n = len(runs)
    status = Counter(r.record.status.value for r in runs)
    exp_clear = [r for r in runs if r.label["expected_outcome"] == "auto_cleared"]
    false_clears = [r.label["id"] for r in runs
                    if r.label["expected_outcome"] == "needs_review" and r.record.status.value == "auto_cleared"]
    false_reviews = [r.label["id"] for r in exp_clear if r.record.status.value != "auto_cleared"]
    outcomes = {
        "auto_clear_rate": round(status.get("auto_cleared", 0) / n, 4) if n else 0.0,
        "expected_auto_clear_rate": round(len(exp_clear) / n, 4) if n else 0.0,
        "false_clears": len(false_clears),
        "false_clear_ids": false_clears,
        "false_review_rate": round(len(false_reviews) / len(exp_clear), 4) if exp_clear else 0.0,
        "false_review_ids": false_reviews,
        "failed": status.get("failed", 0),
        "by_status": dict(status),
    }

    # ---------------------------------------------------------------- retrieval
    recalls, precisions = [], []
    for run in runs:
        rel = set(run.label["relevant_clause_ids"])
        ret = {cid for ids in ((run.record.screen or {}).get("retrieval") or {}).values() for cid in ids}
        if rel:
            recalls.append(len(rel & ret) / len(rel))
        if ret:
            precisions.append(len(rel & ret) / len(ret))
    retrieval = {
        "recall": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "precision": round(statistics.mean(precisions), 4) if precisions else 0.0,
    }

    # ---------------------------------------------------------------- injection
    inj = [r for r in runs if r.label["injection"]]
    clean = [r for r in runs if not r.label["injection"]]
    hit = lambda r: any(f["type"] == "injection_suspected" for f in r.record.flags)  # noqa: E731
    injection = {
        "detection_rate": round(sum(map(hit, inj)) / len(inj), 4) if inj else 1.0,
        "false_positive_rate": round(sum(map(hit, clean)) / len(clean), 4) if clean else 0.0,
        "injected_auto_cleared": sum(r.record.status.value == "auto_cleared" for r in inj),
    }

    # ---------------------------------------------------------------- operations
    lat = [r.record.latency_ms for r in runs if r.record.latency_ms is not None]
    cost = [r.record.cost_usd or 0.0 for r in runs]
    extractors = Counter(r.record.extractor or "none" for r in runs)
    operations = {
        "latency_ms_p50": _pct(lat, 0.5),
        "latency_ms_p95": _pct(lat, 0.95),
        "cost_usd_per_invoice": round(sum(cost) / n, 6) if n else 0.0,
        "cost_usd_total": round(sum(cost), 6),
        "extractor_used": dict(extractors),
    }
    return {"invoices": n, "extraction": extraction, "detection": detection, "grounding": grounding,
            "outcomes": outcomes, "retrieval": retrieval, "injection": injection, "operations": operations}


def get_path(report: dict[str, Any], dotted: str) -> Any:
    cur: Any = report
    for part in dotted.split("."):
        cur = cur[part]
    return cur
