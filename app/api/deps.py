from __future__ import annotations

import hmac
import logging

from fastapi import Depends, Header, HTTPException, Request, status

from app.container import Services

log = logging.getLogger(__name__)


def get_services(request: Request) -> Services:
    return request.app.state.services


def require_api_key(
    x_api_key: str | None = Header(default=None, description="One of API_KEYS"),
    services: Services = Depends(get_services),
) -> str:
    keys = services.settings.api_keys
    if not keys:
        if services.settings.app_env == "prod":
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API_KEYS is not configured")
        return "anonymous-dev"
    if x_api_key and any(hmac.compare_digest(x_api_key, k) for k in keys):
        return f"key:{x_api_key[:4]}"
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-API-Key")
