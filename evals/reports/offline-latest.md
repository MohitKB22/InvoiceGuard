# Eval report: `offline` profile

Generated 2026-12-16 16:08 UTC on 66 golden invoices.
Backends: storage=memory, erp=in-process, extraction_chain=rules, embeddings=hash, reranker=lexical, pii=regex, reasoner=heuristic, drafter=template

**Gate: PASS**

## Detection

| Type | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| over_rate | 1.000 | 1.000 | 1.000 | 12 | 0 | 0 |
| quantity_mismatch | 1.000 | 1.000 | 1.000 | 7 | 0 | 0 |
| wrong_terms | 1.000 | 1.000 | 1.000 | 9 | 0 | 0 |
| duplicate | 1.000 | 1.000 | 1.000 | 6 | 0 | 0 |
| micro | 1.000 | 1.000 | 1.000 | 34 | 0 | 0 |

## Extraction, grounding, outcomes

| Metric | Value |
|---|---|
| Field-level extraction accuracy | 0.949 |
| Extraction accuracy by layout | classic 1.000, freeform 0.167, modern 1.000 |
| Flags citing a clause (citation rate) | 1.000 |
| Correct detections citing the right clause | 1.000 |
| Clause retrieval recall / precision | 0.978 / 0.327 |
| Auto-cleared (expected) | 0.409 (0.470) |
| False clears (must be 0) | 0 |
| Clean invoices sent to review | 0.129 ['INV-0012', 'INV-0014', 'INV-0021', 'INV-0060'] |
| Injection detection / false positives | 1.000 / 0.000 |
| Latency p50 / p95 (ms) | 24.0 / 33.0 |
| Model cost per invoice (USD) | 0.0 |
| Extractor used | {'rules': 66} |
