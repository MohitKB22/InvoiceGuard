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
