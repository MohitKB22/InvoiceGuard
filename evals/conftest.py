from __future__ import annotations

import os
from pathlib import Path

import pytest

# Keep eval libraries from phoning home in CI.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_OUT", "YES")

GOLDEN = Path(__file__).resolve().parent.parent / "data" / "golden"


@pytest.fixture(scope="session")
def offline_runs():  # type: ignore[no-untyped-def]
    from evals.harness import run_set

    runs, svc = run_set(GOLDEN, "offline")
    return runs, svc


@pytest.fixture(scope="session")
def offline_report(offline_runs):  # type: ignore[no-untyped-def]
    from evals.metrics import compute

    return compute(offline_runs[0])


def llm_enabled() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY")) and os.getenv("RUN_LLM_EVALS") == "1"
