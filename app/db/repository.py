"""Invoice repository: one interface, a Postgres implementation and an in-memory one.

The Postgres version doubles as the work queue: workers claim invoices with
``SELECT ... FOR UPDATE SKIP LOCKED``, so any number of worker replicas can run
without a separate broker and without two workers taking the same invoice.
"""

from __future__ import annotations

import copy
import statistics
import threading
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from pydantic import BaseModel, Field
from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AuditEvent, DocumentRow, InvoiceRow
from app.domain import InvoiceStatus, utcnow


class InvoiceRecord(BaseModel):
    id: str
    seq: int = 0
    status: InvoiceStatus
    source: str = "upload"
    filename: str | None = None
    file_sha256: str
    idempotency_key: str | None = None
    vendor_id: str | None = None
    invoice_number: str | None = None
    po_number: str | None = None
    invoice_date: date | None = None
    total: Decimal | None = None
    currency: str | None = None
    extraction: dict[str, Any] | None = None
    extraction_confidence: float | None = None
    extractor: str | None = None
    flags: list[dict[str, Any]] = Field(default_factory=list)
    checks: list[dict[str, Any]] = Field(default_factory=list)
    decision: dict[str, Any] | None = None
    draft: dict[str, Any] | None = None
    screen: dict[str, Any] | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    error: str | None = None
    attempts: int = 0
    available_at: datetime = Field(default_factory=utcnow)
    trace_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class AuditRecord(BaseModel):
    invoice_id: str
    event: str
    actor: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class InvoiceRepository(Protocol):
    def create(self, *, source: str, filename: str | None, file_sha256: str, content: bytes,
               idempotency_key: str | None, status: InvoiceStatus) -> tuple[InvoiceRecord, bool]: ...
    def get(self, invoice_id: str) -> InvoiceRecord | None: ...
    def get_document(self, invoice_id: str) -> bytes | None: ...
    def list(self, status: InvoiceStatus | None = None, limit: int = 50, offset: int = 0) -> list[InvoiceRecord]: ...
    def update(self, invoice_id: str, **fields: Any) -> InvoiceRecord: ...
    def claim_next(self) -> InvoiceRecord | None: ...
    def requeue(self, invoice_id: str, delay_s: float, error: str) -> None: ...
    def find_prior(self, *, seq: int, vendor_id: str, invoice_number: str | None, invoice_date: date | None,
                   total: Decimal | None, file_sha256: str) -> list[InvoiceRecord]: ...
    def add_audit(self, invoice_id: str, event: str, actor: str, payload: dict[str, Any] | None = None) -> None: ...
    def list_audit(self, invoice_id: str) -> list[AuditRecord]: ...
    def stats(self) -> dict[str, Any]: ...


def _stats(records: list[InvoiceRecord]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    for r in records:
        by_status[r.status.value] = by_status.get(r.status.value, 0) + 1
    decided = [r for r in records if r.decision is not None]
    lat = sorted(r.latency_ms for r in records if r.latency_ms is not None)
    cost = [r.cost_usd for r in records if r.cost_usd is not None]
    auto = by_status.get(InvoiceStatus.AUTO_CLEARED.value, 0)
    return {
        "invoices": len(records),
        "by_status": by_status,
        "auto_clear_share": round(auto / len(decided), 4) if decided else None,
        "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
        "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
        "cost_usd_per_invoice": round(sum(cost) / len(cost), 6) if cost else None,
    }


class InMemoryInvoiceRepository:
    def __init__(self) -> None:
        self._rows: dict[str, InvoiceRecord] = {}
        self._docs: dict[str, bytes] = {}
        self._audit: list[AuditRecord] = []
        self._seq = 0
        self._lock = threading.RLock()

    def create(self, *, source, filename, file_sha256, content, idempotency_key, status):  # type: ignore[no-untyped-def]
        with self._lock:
            if idempotency_key:
                for r in self._rows.values():
                    if r.idempotency_key == idempotency_key:
                        return copy.deepcopy(r), False
            self._seq += 1
            rec = InvoiceRecord(id=str(uuid.uuid4()), seq=self._seq, status=status, source=source, filename=filename,
                                file_sha256=file_sha256, idempotency_key=idempotency_key)
            self._rows[rec.id] = rec
            self._docs[rec.id] = content
            return copy.deepcopy(rec), True

    def get(self, invoice_id: str) -> InvoiceRecord | None:
        with self._lock:
            r = self._rows.get(invoice_id)
            return copy.deepcopy(r) if r else None

    def get_document(self, invoice_id: str) -> bytes | None:
        return self._docs.get(invoice_id)

    def list(self, status=None, limit=50, offset=0):  # type: ignore[no-untyped-def]
        with self._lock:
            rows = sorted(self._rows.values(), key=lambda r: r.seq, reverse=True)
            if status:
                rows = [r for r in rows if r.status == status]
            return copy.deepcopy(rows[offset : offset + limit])

    def update(self, invoice_id: str, **fields: Any) -> InvoiceRecord:
        with self._lock:
            rec = self._rows[invoice_id]
            data = rec.model_dump()
            data.update(fields)
            data["updated_at"] = utcnow()
            self._rows[invoice_id] = InvoiceRecord.model_validate(data)
            return copy.deepcopy(self._rows[invoice_id])

    def claim_next(self) -> InvoiceRecord | None:
        with self._lock:
            now = utcnow()
            ready = sorted((r for r in self._rows.values() if r.status == InvoiceStatus.QUEUED and r.available_at <= now),
                           key=lambda r: r.seq)
            if not ready:
                return None
            return self.update(ready[0].id, status=InvoiceStatus.PROCESSING, attempts=ready[0].attempts + 1)

    def requeue(self, invoice_id: str, delay_s: float, error: str) -> None:
        self.update(invoice_id, status=InvoiceStatus.QUEUED, error=error,
                    available_at=utcnow() + timedelta(seconds=delay_s))

    def find_prior(self, *, seq, vendor_id, invoice_number, invoice_date, total, file_sha256):  # type: ignore[no-untyped-def]
        with self._lock:
            out = []
            for r in self._rows.values():
                if r.seq >= seq:
                    continue
                same_file = r.file_sha256 == file_sha256
                same_vendor = r.vendor_id == vendor_id
                same_no = same_vendor and invoice_number and r.invoice_number == invoice_number
                same_amt = (same_vendor and invoice_date and total is not None and r.invoice_date == invoice_date
                            and r.total is not None and r.total == total)
                if same_file or same_no or same_amt:
                    out.append(copy.deepcopy(r))
            return sorted(out, key=lambda r: r.seq)

    def add_audit(self, invoice_id: str, event: str, actor: str, payload: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._audit.append(AuditRecord(invoice_id=invoice_id, event=event, actor=actor, payload=payload or {}))

    def list_audit(self, invoice_id: str) -> list[AuditRecord]:
        return [a for a in self._audit if a.invoice_id == invoice_id]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return _stats(list(self._rows.values()))


_COLUMNS = [c.name for c in InvoiceRow.__table__.columns]


def _rec(row: InvoiceRow) -> InvoiceRecord:
    return InvoiceRecord.model_validate({c: getattr(row, c) for c in _COLUMNS})


def _jsonable(fields: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in fields.items():
        out[k] = v.value if isinstance(v, InvoiceStatus) else v
    return out


class SqlInvoiceRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def create(self, *, source, filename, file_sha256, content, idempotency_key, status):  # type: ignore[no-untyped-def]
        with self._sf.begin() as s:
            if idempotency_key:
                existing = s.scalar(select(InvoiceRow).where(InvoiceRow.idempotency_key == idempotency_key))
                if existing:
                    return _rec(existing), False
            now = utcnow()
            row = InvoiceRow(id=str(uuid.uuid4()), status=status.value, source=source, filename=filename,
                             file_sha256=file_sha256, idempotency_key=idempotency_key, flags=[], checks=[],
                             attempts=0, available_at=now, created_at=now, updated_at=now)
            s.add(row)
            s.flush()
            s.add(DocumentRow(invoice_id=row.id, content=content))
            s.flush()
            s.refresh(row)
            return _rec(row), True

    def get(self, invoice_id: str) -> InvoiceRecord | None:
        with self._sf() as s:
            row = s.get(InvoiceRow, invoice_id)
            return _rec(row) if row else None

    def get_document(self, invoice_id: str) -> bytes | None:
        with self._sf() as s:
            doc = s.get(DocumentRow, invoice_id)
            return bytes(doc.content) if doc else None

    def list(self, status=None, limit=50, offset=0):  # type: ignore[no-untyped-def]
        with self._sf() as s:
            q = select(InvoiceRow).order_by(InvoiceRow.seq.desc()).limit(limit).offset(offset)
            if status:
                q = q.where(InvoiceRow.status == status.value)
            return [_rec(r) for r in s.scalars(q).all()]

    def update(self, invoice_id: str, **fields: Any) -> InvoiceRecord:
        fields = _jsonable(fields)
        fields["updated_at"] = utcnow()
        with self._sf.begin() as s:
            s.execute(update(InvoiceRow).where(InvoiceRow.id == invoice_id).values(**fields))
            row = s.get(InvoiceRow, invoice_id)
            s.refresh(row)
            return _rec(row)

    def claim_next(self) -> InvoiceRecord | None:
        with self._sf.begin() as s:
            row = s.scalars(
                select(InvoiceRow)
                .where(InvoiceRow.status == InvoiceStatus.QUEUED.value, InvoiceRow.available_at <= func.now())
                .order_by(InvoiceRow.seq)
                .limit(1)
                .with_for_update(skip_locked=True)
            ).first()
            if row is None:
                return None
            row.status = InvoiceStatus.PROCESSING.value
            row.attempts = (row.attempts or 0) + 1
            row.updated_at = utcnow()
            s.flush()
            return _rec(row)

    def requeue(self, invoice_id: str, delay_s: float, error: str) -> None:
        self.update(invoice_id, status=InvoiceStatus.QUEUED, error=error,
                    available_at=datetime.now(UTC) + timedelta(seconds=delay_s))

    def find_prior(self, *, seq, vendor_id, invoice_number, invoice_date, total, file_sha256):  # type: ignore[no-untyped-def]
        conds = [InvoiceRow.file_sha256 == file_sha256]
        if vendor_id and invoice_number:
            conds.append(and_(InvoiceRow.vendor_id == vendor_id, InvoiceRow.invoice_number == invoice_number))
        if vendor_id and invoice_date and total is not None:
            conds.append(and_(InvoiceRow.vendor_id == vendor_id, InvoiceRow.invoice_date == invoice_date,
                              InvoiceRow.total == total))
        with self._sf() as s:
            rows = s.scalars(select(InvoiceRow).where(InvoiceRow.seq < seq, or_(*conds)).order_by(InvoiceRow.seq)).all()
            return [_rec(r) for r in rows]

    def add_audit(self, invoice_id: str, event: str, actor: str, payload: dict[str, Any] | None = None) -> None:
        with self._sf.begin() as s:
            s.add(AuditEvent(invoice_id=invoice_id, event=event, actor=actor, payload=payload or {}, created_at=utcnow()))

    def list_audit(self, invoice_id: str) -> list[AuditRecord]:
        with self._sf() as s:
            rows = s.scalars(select(AuditEvent).where(AuditEvent.invoice_id == invoice_id).order_by(AuditEvent.id)).all()
            return [AuditRecord(invoice_id=r.invoice_id, event=r.event, actor=r.actor, payload=r.payload,
                                created_at=r.created_at) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._sf() as s:
            rows = s.scalars(select(InvoiceRow)).all()
            return _stats([_rec(r) for r in rows])
