"""Dispute-draft quality with DeepEval.

* ``ClauseCitationMetric`` (deterministic, always runs): the draft cites every
  clause behind the vendor-facing flags, uses only computed amounts, and does
  not promise payment.
* ``GEval`` with Claude as judge (runs only with RUN_LLM_EVALS=1 and an
  ANTHROPIC_API_KEY): tone, clarity and whether the ask is actionable.
"""

from __future__ import annotations

import os

import pytest

deepeval = pytest.importorskip("deepeval")
from deepeval import assert_test  # noqa: E402
from deepeval.metrics import BaseMetric, GEval  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # noqa: E402

from app.agent.drafter import VENDOR_FACING, allowed_amounts  # noqa: E402
from app.domain import Flag, FlagType, InvoiceExtraction  # noqa: E402
from app.guardrails.injection import InjectionScreen  # noqa: E402
from app.guardrails.output_checks import check_draft  # noqa: E402
from app.guardrails.pii import RegexRedactor  # noqa: E402
from evals.conftest import llm_enabled  # noqa: E402


class ClauseCitationMetric(BaseMetric):
    def __init__(self, flags: list[Flag], inv: InvoiceExtraction, threshold: float = 1.0) -> None:
        self.threshold, self.flags, self.inv = threshold, flags, inv
        self.evaluation_model, self.include_reason, self.async_mode, self.strict_mode = None, True, False, True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:  # type: ignore[no-untyped-def]
        vf = [f for f in self.flags if f.type in VENDOR_FACING]
        violations = check_draft(test_case.actual_output, flags=vf, allowed_amounts=allowed_amounts(self.inv, self.flags),
                                 redactor=RegexRedactor(), screen=InjectionScreen())
        self.score = 0.0 if violations else 1.0
        self.reason = "; ".join(violations) or "cites every clause, only computed amounts, no payment promise"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:  # type: ignore[no-untyped-def]
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:  # type: ignore[override]
        return "ClauseCitation"


def _drafts(offline_runs):  # type: ignore[no-untyped-def]
    runs, _ = offline_runs
    for run in runs:
        flags = [Flag.model_validate(f) for f in run.record.flags]
        if run.record.draft and any(f.type in VENDOR_FACING for f in flags):
            yield run, flags


def test_template_drafts_pass_citation_metric(offline_runs):  # type: ignore[no-untyped-def]
    checked = 0
    for run, flags in _drafts(offline_runs):
        inv = InvoiceExtraction.model_validate(run.record.extraction)
        case = LLMTestCase(input=str([f.message for f in flags]), actual_output=run.record.draft["body"])
        assert_test(case, [ClauseCitationMetric(flags, inv)], run_async=False)
        checked += 1
    assert checked >= 20


class ClaudeJudge(DeepEvalBaseLLM):
    def __init__(self, model: str = "claude-sonnet-5-5") -> None:
        import anthropic

        self.model_name = model
        self._client = anthropic.Anthropic()

    def load_model(self):  # type: ignore[no-untyped-def]
        return self._client

    def generate(self, prompt: str, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
        r = self._client.messages.create(model=self.model_name, max_tokens=1024,
                                         messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    async def a_generate(self, prompt: str, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.model_name


@pytest.mark.llm
@pytest.mark.skipif(not llm_enabled(), reason="set RUN_LLM_EVALS=1 and ANTHROPIC_API_KEY")
def test_claude_drafts_judged_by_geval():  # type: ignore[no-untyped-def]
    from app.agent.drafter import AnthropicDrafter
    from app.integrations.llm import AnthropicLLM

    llm = AnthropicLLM(os.environ["ANTHROPIC_API_KEY"], "app/observability/pricing.yaml")
    drafter = AnthropicDrafter(llm, os.getenv("DRAFTING_MODEL", "claude-sonnet-5-5"), RegexRedactor(), InjectionScreen())
    inv = InvoiceExtraction(invoice_number="ACME/2026/0104", vendor_name="Acme Consulting LLP", po_number="PO-2026-0101")
    flags = [Flag(type=FlagType.OVER_RATE, line_no=1, clause_id="MSA-V1001-2026#3.1",
                  message="Line 1 (CONS-SR) is billed at INR 4,950.00 per hour; the contract rate is INR 4,500.00.",
                  expected="INR 4,500.00 per hour", actual="INR 4,950.00 per hour")]
    draft = drafter.draft(inv, flags, "billing@acme.example")
    assert draft.generated_by == "anthropic", draft.violations
    metric = GEval(
        name="Dispute quality",
        criteria=("The email politely disputes the invoice, states each discrepancy with the contract clause id, "
                  "asks for a corrected invoice or credit note, and does not promise payment."),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=ClaudeJudge(), threshold=0.7,
    )
    assert_test(LLMTestCase(input=flags[0].message, actual_output=draft.body),
                [metric, ClauseCitationMetric(flags, inv)], run_async=False)
