"""Graph state. JSON-compatible only, because it is checkpointed to Postgres.

Raw invoice text never enters the state: the screen node keeps only the
redacted, sanitised text, and the extract node re-reads the PDF locally when
the template parser needs the original.
"""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    invoice_id: str
    seq: int
    file_sha256: str
    screen: dict[str, Any]
    model_text: str
    extraction: dict[str, Any]
    extraction_meta: dict[str, Any]
    vendor: dict[str, Any] | None
    po: dict[str, Any] | None
    prior: list[dict[str, Any]]
    terms: dict[str, Any]
    retrieval: dict[str, list[str]]
    flags: list[dict[str, Any]]
    checks: list[dict[str, Any]]
    dropped_findings: list[dict[str, Any]]
    rationale: str
    reasoner: str
    decision: dict[str, Any]
    draft: dict[str, Any] | None
    review: dict[str, Any] | None
