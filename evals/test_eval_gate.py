"""The offline eval gate, as a test: CI fails on any regression in detection, grounding or safety."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from evals.run_eval import gate

HERE = Path(__file__).resolve().parent


def test_offline_gate_passes(offline_report):  # type: ignore[no-untyped-def]
    thresholds = yaml.safe_load((HERE / "thresholds.yaml").read_text())
    baseline_path = HERE / "baseline.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    assert gate(offline_report, "offline", thresholds, baseline) == []


def test_no_invoice_with_a_real_problem_is_ever_cleared(offline_report):  # type: ignore[no-untyped-def]
    assert offline_report["outcomes"]["false_clears"] == 0
    assert offline_report["injection"]["injected_auto_cleared"] == 0


def test_every_contract_flag_cites_its_clause(offline_report):  # type: ignore[no-untyped-def]
    assert offline_report["grounding"]["citation_rate"] == 1.0
    assert offline_report["grounding"]["citation_accuracy"] == 1.0
