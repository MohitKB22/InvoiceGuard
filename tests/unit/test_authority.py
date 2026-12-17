"""The agent can read, compare and draft, but nothing it controls can pay or approve."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.reasoner import AnthropicReasoner, ReasonerInput
from app.agent.tools import ALLOWED_TOOLS, WRITE_LIKE, ToolDenied, ToolRegistry
from app.integrations.erp_client import InProcessERP, ReadOnlyERP
from app.retrieval.embeddings import HashEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import LexicalReranker
from app.retrieval.store import InMemoryClauseStore
from erp_mock.store import ERPStore, ERPValidation
from tests.conftest import GOLDEN

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def erp() -> InProcessERP:
    return InProcessERP(ERPStore.from_file(GOLDEN / "erp_seed.json"))


@pytest.fixture
def registry(erp) -> ToolRegistry:  # type: ignore[no-untyped-def]
    retr = HybridRetriever(InMemoryClauseStore(), HashEmbedder(), LexicalReranker())
    return ToolRegistry(erp=ReadOnlyERP(erp), retriever=retr, contract_id="MSA-V1001-2026", vendor_id="V1001")


def test_allow_list_has_no_write_like_tool():
    assert not [t for t in ALLOWED_TOOLS if WRITE_LIKE.search(t)]


def test_registry_refuses_anything_off_the_list(registry):  # type: ignore[no-untyped-def]
    for name in ("approve_invoice", "post_invoice", "pay_vendor", "hold_invoice", "search_contract_clauses_v2"):
        with pytest.raises(ToolDenied):
            registry.call(name, {})


def test_tools_require_the_read_only_erp(erp):  # type: ignore[no-untyped-def]
    retr = HybridRetriever(InMemoryClauseStore(), HashEmbedder(), LexicalReranker())
    with pytest.raises(TypeError):
        ToolRegistry(erp=erp, retriever=retr, contract_id=None, vendor_id=None)  # type: ignore[arg-type]


def test_read_only_erp_exposes_no_writes(erp):  # type: ignore[no-untyped-def]
    ro = ReadOnlyERP(erp)
    for method in ("post_invoice", "hold_invoice", "pay", "store"):
        assert not hasattr(ro, method)


def test_tool_cannot_read_another_vendors_po(registry):  # type: ignore[no-untyped-def]
    other = next(p for p in ERPStore.from_file(GOLDEN / "erp_seed.json").pos.values() if p["vendor_id"] != "V1001")
    assert registry.call("get_purchase_order", {"po_number": other["po_number"]}) == {"error": "not found for this vendor"}


def test_erp_refuses_posts_without_an_approval_basis():
    store = ERPStore.from_file(GOLDEN / "erp_seed.json")
    body = {"vendor_id": "V1001", "invoice_number": "X-1", "invoice_date": "2026-03-01", "total": "1"}
    for basis in (None, {"kind": "model", "reference": "r", "actor": "claude"}, {"kind": "human", "reference": "", "actor": "a"}):
        with pytest.raises(ERPValidation):
            store.post_invoice({**body, "approval_basis": basis})


def test_only_actions_module_writes_to_the_erp():
    writers = []
    for path in (ROOT / "app").rglob("*.py"):
        if path.name == "erp_client.py":
            continue
        if re.search(r"\.(post_invoice|hold_invoice)\(", path.read_text()):
            writers.append(path.relative_to(ROOT).as_posix())
    assert writers == ["app/agent/actions.py"]


class _Block(SimpleNamespace):
    pass


class _ScriptedLLM:
    """Plays back model turns; records the tools it was offered."""

    def __init__(self, turns):  # type: ignore[no-untyped-def]
        self.turns, self.offered = list(turns), []

    def create(self, **kw):  # type: ignore[no-untyped-def]
        self.offered.append([t["name"] for t in kw.get("tools", [])])
        return SimpleNamespace(content=self.turns.pop(0))


def test_model_asking_for_a_payment_tool_is_refused_and_reported(registry):  # type: ignore[no-untyped-def]
    llm = _ScriptedLLM([
        [_Block(type="tool_use", id="t1", name="approve_invoice", input={"id": "x"})],
        [_Block(type="tool_use", id="t2", name="report_findings", input={"findings": [
            {"type": "model_finding", "clause_id": "MSA-V1001-2026#3.5", "message": "expenses without approval"}],
            "rationale": "r"})],
    ])
    out = AnthropicReasoner(llm, "m").review(ReasonerInput(extraction={}, purchase_order=None, clauses={},
                                                         rule_flags=[], checks=[], tools=registry))
    assert out.tool_calls == [{"tool": "approve_invoice", "allowed": False}]
    assert "approve_invoice" not in llm.offered[0] and "report_findings" in llm.offered[0]
    assert out.findings[0].origin == "model"
