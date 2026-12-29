"""Authentication runs before FastAPI parses the body, including multipart files."""
import logging
import secrets
import sqlite3
from collections import Counter
from threading import Lock

from fastapi import Depends, HTTPException, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app import tenants

logger = logging.getLogger(__name__)
_active = Counter()
_lock = Lock()


class TenantBoundary:
    """Apply the limit through the final response byte, including streamed files."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        keys = request.headers.getlist("x-rag-api-key")
        path = scope["path"]
        if path == "/health" or (path == "/ready" and not keys):
            return await self.app(scope, receive, send)

        async def reject(code, message, headers=None):
            response = JSONResponse({"detail": message}, status_code=code, headers=headers)
            await response(scope, receive, send)

        try:
            matches = tenants.sites(keys[0]) if len(keys) == 1 and keys[0].isascii() else []
        except sqlite3.Error:
            logger.error("Tenant registry unavailable")
            return await reject(503, "Service unavailable")
        if not matches:
            return await reject(401, "Invalid or missing API key.")
        site, = matches
        with _lock:
            busy = _active[site.name] >= site.limit
            if not busy:
                _active[site.name] += 1
        if busy:
            logger.warning("tenant=%s concurrency limit", site.name)
            return await reject(429, "Site busy", {"Retry-After": "2"})
        try:
            with tenants.bind(site):
                await self.app(scope, receive, send)
        finally:
            with _lock:
                _active[site.name] -= 1


def verify_api_key(request: Request) -> None:
    key = request.headers.get("x-rag-api-key", "")
    if not secrets.compare_digest(tenants.current().digest, tenants.fingerprint(key)):
        raise HTTPException(401, "Invalid or missing API key.")


RequireApiKey = Depends(verify_api_key)
