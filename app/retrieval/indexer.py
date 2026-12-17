"""Index contract files into the clause store.

    python -m app.retrieval.indexer --contracts data/golden/contracts
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.retrieval.chunking import load_contracts
from app.retrieval.hybrid import HybridRetriever

log = logging.getLogger(__name__)


def index_is_current(retriever: HybridRetriever, directory: Path) -> bool:
    """True if the stored vectors came from the embedder now in use.

    Re-embeds one clause and compares it with the stored vector. Catches a model
    change, or a boot where the model failed to load and the hash fallback ran.
    """
    clauses = load_contracts(directory)
    if not clauses or retriever.store.count() < len(clauses):
        return False
    sample = clauses[0]
    stored = retriever.store.vector_for(sample.clause_id)
    if stored is None:
        return False
    fresh = retriever.embedder.embed_documents([f"{sample.heading}. {sample.text}"])[0]
    dot = sum(a * b for a, b in zip(stored, fresh))
    norm = (sum(a * a for a in stored) ** 0.5) * (sum(b * b for b in fresh) ** 0.5) or 1.0
    return dot / norm > 0.99


def index_directory(retriever: HybridRetriever, directory: Path) -> int:
    clauses = load_contracts(directory)
    n = retriever.index(clauses) if clauses else 0
    log.info("indexed contracts", extra={"clauses": n, "directory": str(directory)})
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=Path, default=None)
    args = ap.parse_args()
    from app.config import get_settings
    from app.container import build_services

    settings = get_settings()
    services = build_services(settings, index=False)
    n = index_directory(services.retriever, args.contracts or settings.contracts_dir)
    print(f"indexed {n} clauses into {'pgvector' if settings.use_database else 'memory'}")


if __name__ == "__main__":
    main()
