"""Runtime settings, read from the environment (and a local .env file).

Every external dependency is optional. With no keys set the service runs fully
offline: rule-based extraction, deterministic reasoning, template drafts,
in-memory storage and an in-process ERP mock. Each capability switches on when
its setting is present, so the same code runs in CI, on a laptop and on Render.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # --- service ---------------------------------------------------------
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True
    # NoDecode: read "a,b" from the environment as CSV (the validator below), not as JSON.
    api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list, description="Accepted X-API-Key values")
    public_base_url: str = "http://localhost:8000"
    processing_mode: Literal["inline", "queue"] = "inline"
    demo_enabled: bool = False  # public /demo endpoints that run bundled synthetic invoices

    # --- storage ---------------------------------------------------------
    database_url: str | None = None  # postgresql+psycopg://... ; None -> in-memory
    db_pool_size: int = 5

    # --- ERP -------------------------------------------------------------
    erp_base_url: str | None = None  # None -> in-process mock seeded from erp_seed_path
    erp_seed_path: Path = ROOT / "data" / "golden" / "erp_seed.json"
    erp_timeout_s: float = 5.0
    erp_api_key: str | None = None

    # --- contracts / retrieval -------------------------------------------
    contracts_dir: Path = ROOT / "data" / "golden" / "contracts"
    index_on_startup: bool = True
    embedding_backend: Literal["auto", "fastembed", "hash"] = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_backend: Literal["auto", "cross-encoder", "lexical"] = "auto"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_candidates: int = 20
    retrieval_top_k: int = 5

    # --- models ----------------------------------------------------------
    anthropic_api_key: str | None = None
    reasoning_model: str = "claude-sonnet-5-5"
    drafting_model: str = "claude-sonnet-5-5"
    extraction_api_model: str = "claude-haiku-5-5"
    reasoner_backend: Literal["auto", "anthropic", "heuristic"] = "auto"
    drafter_backend: Literal["auto", "anthropic", "template"] = "auto"
    llm_timeout_s: float = 60.0
    max_tool_rounds: int = 3

    vllm_base_url: str | None = None  # e.g. https://<tunnel>/v1 (OpenAI-compatible)
    vllm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    vllm_api_key: str = "EMPTY"

    extraction_chain: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["vllm", "anthropic", "rules"])
    extraction_min_confidence: float = 0.85

    pricing_path: Path = ROOT / "app" / "observability" / "pricing.yaml"

    # --- guardrails & policy ---------------------------------------------
    pii_backend: Literal["auto", "presidio", "regex"] = "auto"
    injection_threshold: float = 1.0
    auto_clear_enabled: bool = True
    auto_clear_max_total: float = 1_000_000.0
    money_tolerance: float = 0.01

    # --- approvals -------------------------------------------------------
    notify_backend: Literal["log", "slack", "email"] = "log"
    slack_webhook_url: str | None = None
    slack_signing_secret: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    approval_email_to: str | None = None
    approval_email_from: str = "invoiceguard@localhost"

    # --- observability ---------------------------------------------------
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    otel_exporter_otlp_endpoint: str | None = None
    otel_console: bool = False
    service_name: str = "invoiceguard-api"

    # --- worker ----------------------------------------------------------
    worker_poll_interval_s: float = 1.0
    worker_max_attempts: int = 3

    @field_validator("api_keys", "extraction_chain", mode="before")
    @classmethod
    def _split_csv(cls, v):  # type: ignore[no-untyped-def]
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json

                return json.loads(v)
            return [p.strip() for p in v.split(",") if p.strip()]
        return v

    @property
    def use_database(self) -> bool:
        return bool(self.database_url)

    @property
    def sqlalchemy_url(self) -> str | None:
        """Normalise postgres:// URLs (Render, Neon) to the psycopg3 driver."""
        url = self.database_url
        if not url:
            return None
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url

    @property
    def psycopg_url(self) -> str | None:
        """Plain libpq URL for the LangGraph Postgres checkpointer."""
        url = self.sqlalchemy_url
        return url.replace("postgresql+psycopg://", "postgresql://") if url else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
