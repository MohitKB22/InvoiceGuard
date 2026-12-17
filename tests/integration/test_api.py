from __future__ import annotations

import hashlib
import hmac
import json
import time
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from app.integrations.approval_webhook import verify_slack_signature
from app.integrations.erp_client import HttpERP
from app.main import create_app
from tests.conftest import GOLDEN, offline_settings, pdf_bytes

H = {"X-API-Key": "test-key"}


@pytest.fixture
def client():  # type: ignore[no-untyped-def]
    app = create_app(offline_settings(slack_signing_secret="shh"))
    with TestClient(app) as c:
        yield c


def _upload(c, row, **headers):  # type: ignore[no-untyped-def]
    return c.post("/invoices", files={"file": ("inv.pdf", pdf_bytes(row), "application/pdf")}, headers={**H, **headers})


def test_health_and_auth(client):  # type: ignore[no-untyped-def]
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["checks"]["clauses_indexed"] > 100
    assert client.get("/invoices").status_code == 401
    assert client.get("/invoices", headers={"X-API-Key": "nope"}).status_code == 401


def test_upload_review_and_decide(client, golden):  # type: ignore[no-untyped-def]
    row = next(r for r in golden if r["scenario"] == "over_rate")
    r = _upload(client, row)
    assert r.status_code == 202
    inv = client.get(f"/invoices/{r.json()['id']}", headers=H).json()
    assert inv["status"] == "needs_review"
    flag = inv["flags"][0]
    assert flag["type"] == "over_rate" and flag["clause_id"] and flag["evidence"]
    assert flag["clause_id"] in inv["draft"]["body"]
    d = client.post(f"/approvals/{inv['id']}", json={"action": "dispute", "approver": "ap.manager"}, headers=H)
    assert d.status_code == 200 and d.json()["status"] == "disputed"
    again = client.post(f"/approvals/{inv['id']}", json={"action": "approve", "approver": "ap.manager"}, headers=H)
    assert again.status_code == 409


def test_bad_inputs(client):  # type: ignore[no-untyped-def]
    assert client.post("/invoices", files={"file": ("a.pdf", b"hello", "application/pdf")}, headers=H).status_code == 415
    assert client.get("/invoices/does-not-exist", headers=H).status_code == 404
    assert client.post("/approvals/x", json={"action": "pay", "approver": "me"}, headers=H).status_code == 422


def test_idempotency_key_and_duplicate_detection_are_different_things(client, golden):  # type: ignore[no-untyped-def]
    row = next(r for r in golden if r["expected_outcome"] == "auto_cleared" and r["layout"] == "classic")
    a = _upload(client, row, **{"Idempotency-Key": "k1"}).json()
    b = _upload(client, row, **{"Idempotency-Key": "k1"}).json()
    assert a["id"] == b["id"] and b["created"] is False  # client retry: same record
    c = _upload(client, row).json()  # vendor resubmits the same PDF: a duplicate, flagged
    got = client.get(f"/invoices/{c['id']}", headers=H).json()
    assert "duplicate" in got["flags"][0]["type"]


def test_inbound_email_accepts_pdf_attachments(client, golden):  # type: ignore[no-untyped-def]
    r = client.post("/invoices/inbound-email", data={"from": "billing@acme.example"},
                    files=[("attachment1", ("inv.pdf", pdf_bytes(golden[0]), "application/pdf")),
                           ("attachment2", ("notes.txt", b"hi", "text/plain"))], headers=H)
    assert r.status_code == 202 and len(r.json()["accepted"]) == 1


def test_stats_and_metrics(client, golden):  # type: ignore[no-untyped-def]
    for row in golden[:5]:
        _upload(client, row)
    s = client.get("/stats", headers=H).json()
    assert s["invoices"] == 5 and s["latency_ms_p95"] is not None
    assert "ig_invoices_total" in client.get("/metrics").text


def _slack(secret: str, body: bytes, ts: str) -> str:
    return "v0=" + hmac.new(secret.encode(), b"v0:" + ts.encode() + b":" + body, hashlib.sha256).hexdigest()


def test_slack_signature_verification():
    ts = str(int(time.time()))
    assert verify_slack_signature("s", ts, b"x", _slack("s", b"x", ts))
    assert not verify_slack_signature("s", ts, b"x", _slack("other", b"x", ts))
    assert not verify_slack_signature("s", str(int(time.time()) - 600), b"x", _slack("s", b"x", str(int(time.time()) - 600)))


def test_slack_button_resumes_the_review(client, golden):  # type: ignore[no-untyped-def]
    row = next(r for r in golden if r["scenario"] == "wrong_terms_net")
    inv_id = _upload(client, row).json()["id"]
    payload = {"user": {"username": "neha"}, "actions": [{"value": f"{inv_id}:hold"}]}
    body = urlencode({"payload": json.dumps(payload)}).encode()
    ts = str(int(time.time()))
    bad = client.post("/webhooks/slack/actions", content=body, headers={"X-Slack-Request-Timestamp": ts,
                      "X-Slack-Signature": "v0=bad", "Content-Type": "application/x-www-form-urlencoded"})
    assert bad.status_code == 401
    ok = client.post("/webhooks/slack/actions", content=body, headers={"X-Slack-Request-Timestamp": ts,
                     "X-Slack-Signature": _slack("shh", body, ts), "Content-Type": "application/x-www-form-urlencoded"})
    assert ok.status_code == 200 and "on_hold by slack:neha" in ok.json()["text"]


def test_http_erp_client_against_the_mock_service():
    from erp_mock.main import app as erp_app

    erp = HttpERP("http://erp")
    erp._http = TestClient(erp_app)  # same httpx.Client API, no network
    assert erp.ping()
    v = erp.find_vendor("27AAKFA4821M1ZQ", None)
    assert v and v.vendor_id == "V1001"
    seed = json.loads((GOLDEN / "erp_seed.json").read_text())
    po = erp.get_po(seed["purchase_orders"][0]["po_number"])
    assert po and po.lines
    assert erp.get_po("PO-0000-0000") is None
    assert erp_app and TestClient(erp_app).post("/invoices", json={"vendor_id": "V1001", "invoice_number": "Z",
                                                                  "invoice_date": "2026-01-01", "total": "1"}).status_code == 422
