"""Embedders.

* ``FastEmbedEmbedder``  BAAI/bge-small-en-v1.5 (384-d) through ONNX Runtime. No
  torch, ~130 MB RAM, fits a 512 MB instance.
* ``HashEmbedder``       deterministic feature hashing of words and bigrams. No
  download, used in CI and as the fallback when a model cannot be fetched. It
  is lexical, so with it the "hybrid" search is lexical twice over; the eval
  report records which backend produced the numbers.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol

log = logging.getLogger(__name__)
TOKEN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = TOKEN.findall(text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        vec = [0.0] * self.dim
        for f in feats:
            h = hashlib.blake2b(f.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            vec[idx] += 1.0 if h[4] & 1 else -1.0
        vec = [math.copysign(math.log1p(abs(v)), v) for v in vec]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FastEmbedEmbedder:
    name = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model, threads=1)  # small arena on 512 MB hosts
        self.dim = dim
        self.name = f"fastembed:{model}"
        probe = list(self._model.query_embed(["probe"]))[0]
        if len(probe) != dim:
            raise ValueError(f"{model} returns {len(probe)}-d vectors; EMBEDDING_DIM is {dim}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(self._model.query_embed([text]))[0].tolist()


def build_embedder(backend: str, model: str, dim: int) -> Embedder:
    if backend in ("auto", "fastembed"):
        try:
            return FastEmbedEmbedder(model, dim)
        except Exception as exc:
            if backend == "fastembed":
                raise
            log.warning("fastembed unavailable (%s); using hash embeddings", exc.__class__.__name__)
    return HashEmbedder(dim)
