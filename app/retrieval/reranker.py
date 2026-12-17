"""Rerankers for the fused candidate list.

* ``CrossEncoderReranker``  ms-marco-MiniLM-L-6-v2 via fastembed (ONNX).
* ``LexicalReranker``       query-term coverage with a strong bonus for exact
  item-code matches. Item codes like ``CONS-SR`` are the most reliable signal in
  AP text and general-purpose cross-encoders do not weight them specially.

Both are combined with the item-code bonus in ``HybridRetriever``.
"""

from __future__ import annotations

import logging
import re
from typing import Protocol

log = logging.getLogger(__name__)
WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class LexicalReranker:
    name = "lexical"

    def score(self, query: str, documents: list[str]) -> list[float]:
        q = set(WORD.findall(query.lower()))
        out = []
        for d in documents:
            dt = set(WORD.findall(d.lower()))
            out.append(len(q & dt) / (len(q) or 1))
        return out


class CrossEncoderReranker:
    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._enc = TextCrossEncoder(model_name=model, threads=1)
        self.name = f"cross-encoder:{model}"
        list(self._enc.rerank("probe", ["probe"]))

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [float(s) for s in self._enc.rerank(query, documents)]


def build_reranker(backend: str, model: str) -> Reranker:
    if backend in ("auto", "cross-encoder"):
        try:
            return CrossEncoderReranker(model)
        except Exception as exc:
            if backend == "cross-encoder":
                raise
            log.warning("cross-encoder unavailable (%s); using lexical reranker", exc.__class__.__name__)
    return LexicalReranker()
