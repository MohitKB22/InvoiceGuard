"""Thin, instrumented wrappers over the model APIs.

Every call gets an OpenTelemetry span with GenAI attributes (so Langfuse shows
model, tokens and latency), is priced into the per-invoice cost ledger, and is
retried on transient errors. Prompts are logged only after redaction.
"""

from __future__ import annotations

import json
import time
from typing import Any

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.observability import metrics
from app.observability.cost import LLMUsage, price_call, record
from app.observability.tracing import span


def _transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    name = exc.__class__.__name__
    return status in (408, 409, 429, 500, 502, 503, 504, 529) or name in (
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
    )


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, api_key: str, pricing_path: str, timeout_s: float = 60.0) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
        self._pricing = pricing_path

    @retry(
        retry=retry_if_exception(_transient),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, max=8),
        reraise=True,
    )
    def _create(self, **kwargs: Any) -> Any:
        return self._client.messages.create(**kwargs)

    def create(
        self,
        *,
        model: str,
        purpose: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "system": system,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        with span(
            f"llm.{purpose}",
            **{
                "gen_ai.system": "anthropic",
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                "langfuse.observation.type": "generation",
                "ig.purpose": purpose,
            },
        ) as s:
            t0 = time.perf_counter()
            try:
                resp = self._create(**kwargs)
            except Exception:
                metrics.LLM_ERRORS.labels(model, purpose).inc()
                raise
            ms = (time.perf_counter() - t0) * 1000
            usage = resp.usage
            cost = price_call(model, usage.input_tokens, usage.output_tokens, self._pricing)
            s.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
            s.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
            s.set_attribute("gen_ai.response.model", getattr(resp, "model", model))
            s.set_attribute("ig.cost_usd", cost)
            record(LLMUsage(model, purpose, usage.input_tokens, usage.output_tokens, cost, ms))
            return resp


def tool_input(resp: Any, name: str) -> dict[str, Any] | None:
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == name:
            return dict(block.input)
    return None


class OpenAICompatibleLLM:
    """vLLM (or any OpenAI-compatible server). Self-hosted, so priced at 0 per token."""

    provider = "vllm"

    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout_s: float = 60.0) -> None:
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=2)

    def json_completion(
        self, *, model: str, purpose: str, system: str, user: str, schema: dict[str, Any], max_tokens: int = 2048
    ) -> tuple[dict[str, Any], int, int]:
        with span(
            f"llm.{purpose}",
            **{"gen_ai.system": "vllm", "gen_ai.request.model": model, "langfuse.observation.type": "generation"},
        ) as s:
            t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_schema", "json_schema": {"name": "invoice", "schema": schema}},
                )
            except Exception:
                metrics.LLM_ERRORS.labels(model, purpose).inc()
                raise
            ms = (time.perf_counter() - t0) * 1000
            content = resp.choices[0].message.content or "{}"
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
            s.set_attribute("gen_ai.usage.input_tokens", pt)
            s.set_attribute("gen_ai.usage.output_tokens", ct)
            record(LLMUsage(f"vllm:{model}", purpose, pt, ct, 0.0, ms))
            start, end = content.find("{"), content.rfind("}")
            return json.loads(content[start : end + 1] if start >= 0 else "{}"), pt, ct
