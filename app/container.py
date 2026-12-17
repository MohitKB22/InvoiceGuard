"""Wire concrete implementations from settings. One place decides what runs where.

Everything external is optional and degrades to a local stand-in:

    DATABASE_URL       set: Postgres repo, pgvector store, Postgres checkpointer
                       unset: in-memory equivalents
    ERP_BASE_URL       set: HTTP client to the ERP service; unset: in-process mock
    VLLM_BASE_URL      adds the open-model extractor to the chain
    ANTHROPIC_API_KEY  adds Claude extraction, comparison reasoning and drafting
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from typing import Any

from app.agent.drafter import AnthropicDrafter, Drafter, TemplateDrafter
from app.agent.graph import AgentDeps, build_graph
from app.agent.reasoner import AnthropicReasoner, HeuristicReasoner, Reasoner
from app.agent.rules import RuleEngine
from app.agent.service import InvoiceProcessor
from app.config import Settings
from app.db.repository import InMemoryInvoiceRepository, InvoiceRepository, SqlInvoiceRepository
from app.extraction.llm_extractor import AnthropicExtractor, VLLMExtractor
from app.extraction.router import ExtractionRouter, Extractor
from app.extraction.rules_extractor import RulesExtractor
from app.guardrails.injection import InjectionScreen
from app.guardrails.pii import Redactor, build_redactor
from app.integrations.approval_webhook import EmailNotifier, LogNotifier, Notifier, SlackNotifier
from app.integrations.erp_client import HttpERP, InProcessERP
from app.integrations.llm import AnthropicLLM, OpenAICompatibleLLM
from app.retrieval.embeddings import build_embedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import build_reranker
from app.retrieval.store import ClauseStore, InMemoryClauseStore, PgVectorClauseStore
from erp_mock.store import ERPStore

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    repo: InvoiceRepository
    erp: Any
    retriever: HybridRetriever
    router: ExtractionRouter
    redactor: Redactor
    screen: InjectionScreen
    reasoner: Reasoner
    drafter: Drafter
    notifier: Notifier
    processor: InvoiceProcessor
    graph: Any
    engine: Any = None
    closers: list[Any] = field(default_factory=list)

    def backends(self) -> dict[str, str]:
        return {
            "storage": "postgres" if self.engine is not None else "memory",
            "erp": "http" if isinstance(self.erp, HttpERP) else "in-process",
            "extraction_chain": ",".join(self.router.chain),
            "embeddings": self.retriever.embedder.name,
            "reranker": self.retriever.reranker.name,
            "pii": self.redactor.name,
            "reasoner": self.reasoner.name,
            "drafter": self.drafter.name,
        }

    def close(self) -> None:
        for c in self.closers:
            with contextlib.suppress(Exception):
                c()


def _extractors(s: Settings, llm: AnthropicLLM | None) -> list[Extractor]:
    out: list[Extractor] = []
    for name in s.extraction_chain:
        if name == "vllm" and s.vllm_base_url:
            out.append(VLLMExtractor(OpenAICompatibleLLM(s.vllm_base_url, s.vllm_api_key, s.llm_timeout_s), s.vllm_model))
        elif name == "anthropic" and llm is not None:
            out.append(AnthropicExtractor(llm, s.extraction_api_model))
        elif name == "rules":
            out.append(RulesExtractor())
    return out or [RulesExtractor()]


def _notifier(s: Settings) -> Notifier:
    if s.notify_backend == "slack" and s.slack_webhook_url:
        return SlackNotifier(s.slack_webhook_url)
    if s.notify_backend == "email" and s.smtp_host and s.approval_email_to:
        return EmailNotifier(s.smtp_host, s.smtp_port, s.smtp_user, s.smtp_password, s.approval_email_from,
                             s.approval_email_to)
    return LogNotifier()


def build_services(s: Settings, *, index: bool | None = None, erp: Any = None) -> Services:
    closers: list[Any] = []
    engine = None
    if s.use_database:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        from app.db.session import init_db, make_engine, make_session_factory

        engine = make_engine(s.sqlalchemy_url, s.db_pool_size)
        init_db(engine)
        sf = make_session_factory(engine)
        repo: InvoiceRepository = SqlInvoiceRepository(sf)
        store: ClauseStore = PgVectorClauseStore(sf)
        pool = ConnectionPool(s.psycopg_url, min_size=1, max_size=s.db_pool_size, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        closers += [pool.close, engine.dispose]
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        repo = InMemoryInvoiceRepository()
        store = InMemoryClauseStore()
        checkpointer = InMemorySaver()

    if erp is None:
        erp = HttpERP(s.erp_base_url, s.erp_timeout_s, s.erp_api_key) if s.erp_base_url else InProcessERP(
            ERPStore.from_file(s.erp_seed_path))

    retriever = HybridRetriever(
        store,
        build_embedder(s.embedding_backend, s.embedding_model, s.embedding_dim),
        build_reranker(s.reranker_backend, s.reranker_model),
        candidates=s.retrieval_candidates,
        top_k=s.retrieval_top_k,
    )
    if index if index is not None else s.index_on_startup:
        from app.retrieval.indexer import index_directory, index_is_current

        if not s.use_database or not index_is_current(retriever, s.contracts_dir):
            index_directory(retriever, s.contracts_dir)

    llm = AnthropicLLM(s.anthropic_api_key, str(s.pricing_path), s.llm_timeout_s) if s.anthropic_api_key else None
    redactor = build_redactor(s.pii_backend)
    screen = InjectionScreen(s.injection_threshold)
    router = ExtractionRouter(_extractors(s, llm), s.extraction_min_confidence)

    use_llm_reasoner = llm is not None and s.reasoner_backend in ("auto", "anthropic")
    reasoner: Reasoner = (AnthropicReasoner(llm, s.reasoning_model, s.max_tool_rounds) if use_llm_reasoner
                          else HeuristicReasoner())
    use_llm_drafter = llm is not None and s.drafter_backend in ("auto", "anthropic")
    drafter: Drafter = (AnthropicDrafter(llm, s.drafting_model, redactor, screen) if use_llm_drafter
                        else TemplateDrafter())
    notifier = _notifier(s)

    deps = AgentDeps(
        repo=repo, erp_reader=erp, erp_writer=erp, retriever=retriever, router=router, redactor=redactor,
        screen=screen, rules=RuleEngine(s.money_tolerance, s.auto_clear_max_total), reasoner=reasoner,
        drafter=drafter, notifier=notifier, public_base_url=s.public_base_url, auto_clear_enabled=s.auto_clear_enabled,
    )
    graph = build_graph(deps, checkpointer)
    services = Services(
        settings=s, repo=repo, erp=erp, retriever=retriever, router=router, redactor=redactor, screen=screen,
        reasoner=reasoner, drafter=drafter, notifier=notifier, processor=InvoiceProcessor(repo, graph), graph=graph,
        engine=engine, closers=closers,
    )
    log.info("services ready", extra={"backends": services.backends()})
    return services
