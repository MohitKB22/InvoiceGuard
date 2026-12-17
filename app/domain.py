"""Core domain types shared by every layer.

Money is always ``Decimal``. Anything that crosses a model boundary (LLM
output, HTTP body, checkpoint state) is a Pydantic model so it is validated on
the way in and serialised deterministically on the way out.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


def canonical_hash(payload: Any) -> str:
    """Stable SHA-256 of a JSON-able payload (used as an audit reference)."""
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


class LineItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    line_no: int = Field(ge=1)
    sku: str | None = Field(default=None, description="Vendor item / service code, e.g. CONS-SR")
    description: str = ""
    quantity: Decimal
    unit: str | None = None
    unit_price: Decimal
    amount: Decimal


class InvoiceExtraction(BaseModel):
    """Fields pulled from an invoice document. Bank details are deliberately absent."""

    model_config = ConfigDict(extra="ignore")

    invoice_number: str | None = None
    vendor_name: str | None = None
    vendor_tax_id: str | None = Field(default=None, description="GSTIN or other business tax id")
    po_number: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    payment_terms: str | None = Field(default=None, description="As written, e.g. 'Net 45'")
    currency: str | None = None
    lines: list[LineItem] = Field(default_factory=list)
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = None


HEADER_FIELDS = (
    "invoice_number",
    "vendor_name",
    "vendor_tax_id",
    "po_number",
    "invoice_date",
    "due_date",
    "payment_terms",
    "currency",
    "subtotal",
    "tax",
    "total",
)


class ExtractionAttempt(BaseModel):
    extractor: str
    confidence: float
    ok: bool
    error: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class ExtractionResult(BaseModel):
    invoice: InvoiceExtraction
    confidence: float
    confidence_breakdown: dict[str, float] = Field(default_factory=dict)
    extractor: str
    attempts: list[ExtractionAttempt] = Field(default_factory=list)
    low_confidence: bool = False


# ---------------------------------------------------------------------------
# Contracts and ERP records
# ---------------------------------------------------------------------------


class Clause(BaseModel):
    clause_id: str  # e.g. MSA-V1001-2026#3.2
    contract_id: str
    vendor_id: str
    section: str
    heading: str
    text: str
    effective_date: date | None = None


class RetrievedClause(BaseModel):
    clause: Clause
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None


class Vendor(BaseModel):
    vendor_id: str
    name: str
    tax_id: str
    contract_id: str
    currency: str = "INR"
    email: str | None = None
    status: Literal["active", "blocked"] = "active"


class POLine(BaseModel):
    line_no: int
    sku: str
    description: str
    quantity: Decimal
    unit: str
    unit_price: Decimal
    invoiced_quantity: Decimal = Decimal("0")

    @property
    def remaining(self) -> Decimal:
        return self.quantity - self.invoiced_quantity


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    contract_id: str
    issued_on: date
    currency: str = "INR"
    status: Literal["open", "closed"] = "open"
    lines: list[POLine]


class PostedInvoice(BaseModel):
    """An invoice the ERP already holds (posted for a payment run, paid or on hold)."""

    erp_invoice_id: str
    vendor_id: str
    invoice_number: str
    po_number: str | None
    invoice_date: date
    total: Decimal
    status: Literal["posted", "paid", "on_hold"]
    approval_basis: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Findings and decisions
# ---------------------------------------------------------------------------


class FlagType(StrEnum):
    OVER_RATE = "over_rate"
    QUANTITY_MISMATCH = "quantity_mismatch"
    WRONG_TERMS = "wrong_terms"
    DUPLICATE = "duplicate"
    PO_NOT_FOUND = "po_not_found"
    UNKNOWN_VENDOR = "unknown_vendor"
    RATE_NOT_FOUND = "rate_not_found"
    MATH_MISMATCH = "math_mismatch"
    LOW_CONFIDENCE = "low_extraction_confidence"
    INJECTION_SUSPECTED = "injection_suspected"
    MODEL_FINDING = "model_finding"
    POLICY_REVIEW = "policy_review"


# The four detection targets the success metrics are measured on.
DETECTION_TYPES = (
    FlagType.OVER_RATE,
    FlagType.QUANTITY_MISMATCH,
    FlagType.WRONG_TERMS,
    FlagType.DUPLICATE,
)

# Flags that rest on a contract term and therefore must cite a clause id.
CONTRACT_GROUNDED = frozenset(
    {
        FlagType.OVER_RATE,
        FlagType.QUANTITY_MISMATCH,
        FlagType.WRONG_TERMS,
        FlagType.DUPLICATE,
        FlagType.PO_NOT_FOUND,
        FlagType.MODEL_FINDING,
    }
)


class Evidence(BaseModel):
    source: Literal["contract", "purchase_order", "erp", "invoice", "guardrail", "policy"]
    ref: str
    excerpt: str


class Flag(BaseModel):
    type: FlagType
    severity: Literal["low", "medium", "high"] = "medium"
    message: str
    line_no: int | None = None
    expected: str | None = None
    actual: str | None = None
    clause_id: str | None = None
    amount_at_risk: Decimal | None = None
    origin: Literal["rules", "model", "guardrail", "policy"] = "rules"
    evidence: list[Evidence] = Field(default_factory=list)


class CheckResult(BaseModel):
    """A check that ran, pass or fail, with the clauses it consulted (audit trail)."""

    name: str
    passed: bool
    clause_ids: list[str] = Field(default_factory=list)
    detail: str = ""


class InvoiceStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    AUTO_CLEARED = "auto_cleared"
    APPROVED = "approved"
    REJECTED = "rejected"
    DISPUTED = "disputed"
    ON_HOLD = "on_hold"
    FAILED = "failed"


TERMINAL_STATUSES = frozenset(
    {
        InvoiceStatus.AUTO_CLEARED,
        InvoiceStatus.APPROVED,
        InvoiceStatus.REJECTED,
        InvoiceStatus.DISPUTED,
        InvoiceStatus.ON_HOLD,
        InvoiceStatus.FAILED,
    }
)


class ReviewAction(StrEnum):
    APPROVE = "approve"  # post to ERP for the payment run (human basis)
    REJECT = "reject"  # do not pay; nothing is written to the ERP
    DISPUTE = "dispute"  # send the dispute draft to the vendor; nothing posted
    HOLD = "hold"  # place on hold in the ERP


class ApprovalRequest(BaseModel):
    action: ReviewAction
    approver: str = Field(min_length=2, max_length=120)
    note: str | None = Field(default=None, max_length=2000)


class ApprovalBasis(BaseModel):
    """Why a write to the ERP is allowed. There is no other way to call the writer."""

    kind: Literal["rule_check", "human"]
    reference: str  # rule-report hash, or the approval id
    actor: str  # "invoiceguard-rules" or the approver's identity


class Decision(BaseModel):
    outcome: InvoiceStatus
    reasons: list[str] = Field(default_factory=list)
    decided_by: str
    rule_report_hash: str | None = None
    erp_invoice_id: str | None = None
    decided_at: datetime = Field(default_factory=utcnow)


class DisputeDraft(BaseModel):
    subject: str
    body: str
    to: str | None = None
    generated_by: str = "template"
    checks_passed: bool = True
    violations: list[str] = Field(default_factory=list)
