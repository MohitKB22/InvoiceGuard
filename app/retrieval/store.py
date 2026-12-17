"""Clause stores: pgvector in Postgres, or in memory with the same interface.

Clauses live in the same Postgres as invoices and decisions (table
``contract_chunks``, HNSW index on cosine distance). Every search is scoped to
one contract, so a flag can only ever cite the vendor's own agreement.
"""

from __future__ import annotations

import math
from typing import Protocol

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.domain import Clause


class ClauseStore(Protocol):
    def upsert(self, clauses: list[Clause], vectors: list[list[float]]) -> None: ...
    def dense_search(self, contract_id: str, vector: list[float], k: int) -> list[tuple[Clause, float]]: ...
    def clauses_for(self, contract_id: str) -> list[Clause]: ...
    def get(self, clause_id: str) -> Clause | None: ...
    def vector_for(self, clause_id: str) -> list[float] | None: ...
    def count(self) -> int: ...


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryClauseStore:
    def __init__(self) -> None:
        self._rows: dict[str, tuple[Clause, list[float]]] = {}

    def upsert(self, clauses: list[Clause], vectors: list[list[float]]) -> None:
        for c, v in zip(clauses, vectors):
            self._rows[c.clause_id] = (c, v)

    def dense_search(self, contract_id: str, vector: list[float], k: int) -> list[tuple[Clause, float]]:
        scored = [(c, _cos(vector, v)) for c, v in self._rows.values() if c.contract_id == contract_id]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

    def clauses_for(self, contract_id: str) -> list[Clause]:
        return sorted((c for c, _ in self._rows.values() if c.contract_id == contract_id), key=lambda c: c.clause_id)

    def get(self, clause_id: str) -> Clause | None:
        row = self._rows.get(clause_id)
        return row[0] if row else None

    def vector_for(self, clause_id: str) -> list[float] | None:
        row = self._rows.get(clause_id)
        return list(row[1]) if row else None

    def count(self) -> int:
        return len(self._rows)


class PgVectorClauseStore:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    @staticmethod
    def _to_clause(row) -> Clause:  # type: ignore[no-untyped-def]
        return Clause(
            clause_id=row.clause_id, contract_id=row.contract_id, vendor_id=row.vendor_id,
            section=row.section, heading=row.heading, text=row.text, effective_date=row.effective_date,
        )

    def upsert(self, clauses: list[Clause], vectors: list[list[float]]) -> None:
        from app.db.models import ContractChunk

        with self._sf.begin() as s:
            ids = [c.clause_id for c in clauses]
            s.execute(delete(ContractChunk).where(ContractChunk.clause_id.in_(ids)))
            for c, v in zip(clauses, vectors):
                s.add(ContractChunk(
                    clause_id=c.clause_id, contract_id=c.contract_id, vendor_id=c.vendor_id, section=c.section,
                    heading=c.heading, text=c.text, effective_date=c.effective_date, embedding=v,
                ))

    def dense_search(self, contract_id: str, vector: list[float], k: int) -> list[tuple[Clause, float]]:
        from app.db.models import ContractChunk

        dist = ContractChunk.embedding.cosine_distance(vector)
        with self._sf() as s:
            rows = s.execute(
                select(ContractChunk, dist.label("d")).where(ContractChunk.contract_id == contract_id).order_by(dist).limit(k)
            ).all()
            return [(self._to_clause(r[0]), 1.0 - float(r[1])) for r in rows]

    def clauses_for(self, contract_id: str) -> list[Clause]:
        from app.db.models import ContractChunk

        with self._sf() as s:
            rows = s.scalars(
                select(ContractChunk).where(ContractChunk.contract_id == contract_id).order_by(ContractChunk.clause_id)
            ).all()
            return [self._to_clause(r) for r in rows]

    def get(self, clause_id: str) -> Clause | None:
        from app.db.models import ContractChunk

        with self._sf() as s:
            row = s.get(ContractChunk, clause_id)
            return self._to_clause(row) if row else None

    def vector_for(self, clause_id: str) -> list[float] | None:
        from app.db.models import ContractChunk

        with self._sf() as s:
            row = s.get(ContractChunk, clause_id)
            return [float(x) for x in row.embedding] if row is not None else None

    def count(self) -> int:
        from app.db.models import ContractChunk

        with self._sf() as s:
            return int(s.scalar(select(func.count()).select_from(ContractChunk)) or 0)
