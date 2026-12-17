from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.config import Settings
from app.container import Services, build_services
from app.extraction.pdf import pdf_to_text

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden"


def offline_settings(**overrides) -> Settings:  # type: ignore[no-untyped-def]
    base = dict(
        app_env="test", database_url=None, erp_base_url=None, anthropic_api_key=None, vllm_base_url=None,
        embedding_backend="hash", reranker_backend="lexical", pii_backend="regex", api_keys=["test-key"],
        langfuse_public_key=None, langfuse_secret_key=None, log_json=False, log_level="WARNING",
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="session")
def golden() -> list[dict]:
    return [json.loads(line) for line in (GOLDEN / "labels.jsonl").read_text().splitlines()]


@pytest.fixture(scope="session")
def golden_by_id(golden) -> dict[str, dict]:  # type: ignore[no-untyped-def]
    return {r["id"]: r for r in golden}


def pdf_bytes(row: dict) -> bytes:
    return (GOLDEN / row["file"]).read_bytes()


def pdf_text(row: dict) -> str:
    return pdf_to_text(pdf_bytes(row))


@pytest.fixture
def services() -> Services:
    return build_services(offline_settings())


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set (integration tests need Postgres + pgvector)")
    return url
