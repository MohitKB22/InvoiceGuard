"""Human decisions: the only way an exception reaches the ERP.

``POST /approvals/{id}`` is called by a reviewer (or the review UI); Slack's
interactive buttons arrive at ``/webhooks/slack/actions`` and are verified with
the Slack signing secret before taking the same path.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import parse_qs

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.agent.service import ReviewConflict
from app.api.deps import get_services, require_api_key
from app.api.invoices import _detail
from app.container import Services
from app.domain import ApprovalRequest, ReviewAction
from app.integrations.approval_webhook import verify_slack_signature
from app.integrations.erp_client import ERPDuplicate, ERPUnavailable

log = logging.getLogger(__name__)
router = APIRouter(tags=["approvals"])


def _decide(services: Services, invoice_id: str, req: ApprovalRequest) -> dict[str, Any]:
    try:
        rec = services.processor.resume(invoice_id, req)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "invoice not found") from exc
    except ReviewConflict as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ERPDuplicate as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, f"ERP already holds this invoice: {exc}") from exc
    except ERPUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "ERP unavailable; decision not applied, retry") from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    return _detail(rec, services)


@router.post("/approvals/{invoice_id}", summary="Record a reviewer's decision and resume the agent")
def approve(invoice_id: str, body: ApprovalRequest, services: Services = Depends(get_services),
            _caller: str = Depends(require_api_key)) -> dict[str, Any]:
    return _decide(services, invoice_id, body)


@router.post("/webhooks/slack/actions", summary="Slack interactive-button callback (signed)")
async def slack_actions(request: Request, services: Services = Depends(get_services)) -> dict[str, Any]:
    secret = services.settings.slack_signing_secret
    if not secret:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Slack integration not configured")
    body = await request.body()
    if not verify_slack_signature(secret, request.headers.get("X-Slack-Request-Timestamp", ""), body,
                                  request.headers.get("X-Slack-Signature", "")):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "bad Slack signature")
    payload = json.loads(parse_qs(body.decode()).get("payload", ["{}"])[0])
    action = (payload.get("actions") or [{}])[0]
    invoice_id, _, verb = str(action.get("value", "")).partition(":")
    user = payload.get("user", {})
    approver = f"slack:{user.get('username') or user.get('id') or 'unknown'}"
    try:
        req = ApprovalRequest(action=ReviewAction(verb), approver=approver)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "unknown action") from exc
    result = _decide(services, invoice_id, req)
    return {"text": f"Invoice {result.get('invoice_number')}: {result['status']} by {approver}"}
