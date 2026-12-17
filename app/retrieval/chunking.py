"""Split a contract into one chunk per numbered clause.

Clause boundaries are the natural unit here: a flag has to cite one clause, so
a chunk that straddles two clauses would make citations ambiguous. Each chunk
keeps a stable id ``<contract_id>#<section>`` (e.g. ``MSA-V1001-2026#3.1``) and,
for amendments, the date the clause takes effect.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from app.domain import Clause

HEADING = re.compile(r"^(?P<section>A?\d+\.\d+)\s+(?P<heading>\S.*)$")
EFFECT = re.compile(r"\b(?:with effect from|effective from|effective)\s+(\d{4}-\d{2}-\d{2})", re.I)


def parse_contract(text: str) -> list[Clause]:
    header: dict[str, str] = {}
    body = text
    if "\n---\n" in text:
        head, body = text.split("\n---\n", 1)
        for line in head.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                header[k.strip().upper()] = v.strip()
    contract_id = header.get("CONTRACT_ID")
    vendor_id = header.get("VENDOR_ID")
    if not contract_id or not vendor_id:
        raise ValueError("contract header needs CONTRACT_ID and VENDOR_ID")
    contract_start = date.fromisoformat(header["EFFECTIVE"]) if header.get("EFFECTIVE") else None

    clauses: list[Clause] = []
    current: dict[str, str] | None = None
    buf: list[str] = []

    def flush() -> None:
        if current is None:
            return
        text_ = " ".join(s.strip() for s in buf if s.strip())
        m = EFFECT.search(text_)
        eff = date.fromisoformat(m.group(1)) if m else contract_start
        clauses.append(
            Clause(
                clause_id=f"{contract_id}#{current['section']}",
                contract_id=contract_id,
                vendor_id=vendor_id,
                section=current["section"],
                heading=current["heading"].strip(),
                text=text_,
                effective_date=eff,
            )
        )

    for line in body.splitlines():
        m = HEADING.match(line.strip())
        if m:
            flush()
            current, buf = m.groupdict(), []
        elif current is not None:
            buf.append(line)
    flush()
    return clauses


def load_contracts(directory: Path) -> list[Clause]:
    out: list[Clause] = []
    for path in sorted(directory.glob("*.txt")):
        out.extend(parse_contract(path.read_text()))
    return out
