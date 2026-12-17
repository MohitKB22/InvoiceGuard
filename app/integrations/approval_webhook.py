"""Tell a person an invoice needs them, and verify their click when it comes back.

Outbound: Slack (Block Kit with Approve / Reject / Dispute / Hold buttons),
email (SMTP), or the log. Inbound: Slack's interactive-message callback,
verified with the app's signing secret (v0 HMAC-SHA256, 5-minute window), then
handed to the same code path as ``POST /approvals/{id}``.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import smtplib
import time
from email.message import EmailMessage
from typing import Any, Protocol

import httpx

from app.domain import Flag

log = logging.getLogger(__name__)


class Notifier(Protocol):
    def notify_review(self, *, invoice_id: str, summary: dict[str, Any], flags: list[Flag], link: str) -> None: ...


def _lines(summary: dict[str, Any], flags: list[Flag]) -> list[str]:
    head = (
        f"Invoice {summary.get('invoice_number') or '?'} from {summary.get('vendor_name') or 'unknown vendor'}"
        f" for INR {summary.get('total') or '?'} needs review."
    )
    out = [head]
    for f in flags[:8]:
        cite = f" [{f.clause_id}]" if f.clause_id else ""
        out.append(f"- {f.type.value}: {f.message}{cite}")
    return out


class LogNotifier:
    def notify_review(self, *, invoice_id: str, summary: dict[str, Any], flags: list[Flag], link: str) -> None:
        log.info("review needed", extra={"invoice_id": invoice_id, "flags": [f.type.value for f in flags], "link": link})


class SlackNotifier:
    def __init__(self, webhook_url: str) -> None:
        self._url = webhook_url

    def notify_review(self, *, invoice_id: str, summary: dict[str, Any], flags: list[Flag], link: str) -> None:
        text = "\n".join(_lines(summary, flags))
        buttons = [
            {"type": "button", "text": {"type": "plain_text", "text": label}, "action_id": f"ig_{action}",
             "value": f"{invoice_id}:{action}", **({"style": style} if style else {})}
            for label, action, style in (
                ("Approve", "approve", "primary"), ("Dispute", "dispute", None),
                ("Hold", "hold", None), ("Reject", "reject", "danger"),
            )
        ]
        body = {
            "text": text,
            "blocks": [
                {"type": "section", "text": {"type": "mrkdwn", "text": text}},
                {"type": "context", "elements": [{"type": "mrkdwn", "text": f"<{link}|Open evidence>"}]},
                {"type": "actions", "block_id": f"ig_review_{invoice_id}", "elements": buttons},
            ],
        }
        try:
            httpx.post(self._url, json=body, timeout=5).raise_for_status()
        except httpx.HTTPError as exc:  # never fail processing because Slack is down
            log.warning("slack notify failed: %s", exc.__class__.__name__)


class EmailNotifier:
    def __init__(self, host: str, port: int, user: str | None, password: str | None, sender: str, to: str) -> None:
        self.host, self.port, self.user, self.password, self.sender, self.to = host, port, user, password, sender, to

    def notify_review(self, *, invoice_id: str, summary: dict[str, Any], flags: list[Flag], link: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = f"[InvoiceGuard] Review needed: {summary.get('invoice_number') or invoice_id}"
        msg["From"], msg["To"] = self.sender, self.to
        msg.set_content("\n".join([*_lines(summary, flags), "", f"Review and decide: {link}"]))
        try:
            with smtplib.SMTP(self.host, self.port, timeout=10) as s:
                s.starttls()
                if self.user and self.password:
                    s.login(self.user, self.password)
                s.send_message(msg)
        except (OSError, smtplib.SMTPException) as exc:
            log.warning("email notify failed: %s", exc.__class__.__name__)


def verify_slack_signature(signing_secret: str, timestamp: str, body: bytes, signature: str, now: float | None = None) -> bool:
    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return False
    if abs((now or time.time()) - ts) > 300:
        return False
    base = b"v0:" + timestamp.encode() + b":" + body
    expected = "v0=" + hmac.new(signing_secret.encode(), base, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature or "")
