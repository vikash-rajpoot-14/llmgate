"""OpenAI-compatible, health, metrics, and admin routes."""

from __future__ import annotations

import hmac
import time
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import Response

from llmgate.context import AppContext
from llmgate.db.session import ping_database
from llmgate.errors import AuthenticationError, InvalidRequestError

openai_router = APIRouter()
meta_router = APIRouter()
admin_router = APIRouter(prefix="/admin")


def _ctx(request: Request) -> AppContext:
    ctx: AppContext | None = getattr(request.app.state, "ctx", None)
    if ctx is None:
        raise InvalidRequestError("gateway is not ready")
    return ctx


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", "")
    return value if isinstance(value, str) else ""


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _require_admin(request: Request, authorization: str | None) -> None:
    settings = _ctx(request).settings
    if not settings.admin_token:
        raise AuthenticationError("admin API is disabled")
    if authorization is None or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Missing admin token")
    token = authorization.split(" ", 1)[1].strip()
    expected = hashlib_digest(settings.admin_token)
    actual = hashlib_digest(token)
    if not hmac.compare_digest(expected, actual):
        raise AuthenticationError("Invalid admin token")


def hashlib_digest(value: str) -> bytes:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).digest()


@meta_router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@meta_router.get("/readyz")
async def readyz(request: Request) -> Response:
    ctx = _ctx(request)
    redis_ok = False
    try:
        redis_ok = bool(await ctx.text_redis.ping())
    except Exception:
        redis_ok = False
    database_ok = await ping_database(ctx.gateway.usage.sessions)
    semantic = "ok" if ctx.gateway.semantic_cache.available else "unavailable"
    ready = redis_ok and database_ok
    body = {
        "status": "ready" if ready else "not_ready",
        "redis": "ok" if redis_ok else "error",
        "postgres": "ok" if database_ok else "error",
        "semantic_cache": semantic,
    }
    return Response(
        content=_json(body),
        media_type="application/json",
        status_code=200 if ready else 503,
    )


@meta_router.get("/metrics")
async def metrics(request: Request) -> Response:
    ctx = _ctx(request)
    return Response(content=ctx.metrics.render(), media_type=ctx.metrics.content_type)


@openai_router.get("/v1/models")
async def list_models(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    allowed: set[str] | None = None
    if ctx.settings.auth_enabled:
        raw = _bearer(request)
        if not raw:
            raise AuthenticationError("Missing API key")
        key = await ctx.keys.authenticate(raw)
        if key is None:
            raise AuthenticationError("Invalid API key")
        if key.models:
            allowed = set(key.models)
    created = int(time.time())
    data = []
    for name in ctx.gateway.router.routes.public_models():
        if allowed is not None and name not in allowed:
            continue
        target = ctx.gateway.router.routes.resolve(name)[0]
        data.append({"id": name, "object": "model", "created": created, "owned_by": target.provider})
    return {"object": "list", "data": data}


@openai_router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    ctx = _ctx(request)
    body = await _json_object(request)
    return await ctx.gateway.chat(
        body=body,
        api_key=_bearer(request),
        cache_header=request.headers.get("x-llmgate-cache"),
        request_id=_request_id(request),
    )


@openai_router.post("/v1/embeddings")
async def embeddings(request: Request) -> Response:
    ctx = _ctx(request)
    body = await _json_object(request)
    return await ctx.gateway.embeddings(
        body=body,
        api_key=_bearer(request),
        cache_header=request.headers.get("x-llmgate-cache"),
        request_id=_request_id(request),
    )


class CreateKeyBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    rpm_limit: int = Field(default=60, gt=0)
    tpm_limit: int = Field(default=100_000, gt=0)
    budget_usd: Decimal | None = Field(default=None, ge=0)
    models: list[str] = Field(default_factory=list)


@admin_router.post("/keys")
async def create_key(
    payload: CreateKeyBody,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(request, authorization)
    info, raw = await _ctx(request).keys.create(
        name=payload.name,
        rpm_limit=payload.rpm_limit,
        tpm_limit=payload.tpm_limit,
        budget_usd=payload.budget_usd,
        models=payload.models,
    )
    return {
        "id": info.id,
        "name": info.name,
        "prefix": info.prefix,
        "api_key": raw,
        "rpm_limit": info.rpm_limit,
        "tpm_limit": info.tpm_limit,
        "budget_usd": None if info.budget_usd is None else str(info.budget_usd),
        "models": list(info.models),
    }


@admin_router.get("/keys")
async def list_keys(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(request, authorization)
    keys = await _ctx(request).keys.list_keys()
    return {
        "data": [
            {
                "id": key.id,
                "name": key.name,
                "prefix": key.prefix,
                "rpm_limit": key.rpm_limit,
                "tpm_limit": key.tpm_limit,
                "budget_usd": None if key.budget_usd is None else str(key.budget_usd),
                "spent_usd": str(key.spent_usd),
                "models": list(key.models),
                "is_active": key.is_active,
            }
            for key in keys
        ]
    }


@admin_router.post("/keys/{key_id}/revoke")
async def revoke_key(
    key_id: str,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(request, authorization)
    revoked = await _ctx(request).keys.revoke(key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"id": key_id, "revoked": True}


@admin_router.get("/usage")
async def usage(
    request: Request,
    authorization: str | None = Header(default=None),
    key_id: str | None = None,
    hours: int = 24,
) -> dict[str, Any]:
    _require_admin(request, authorization)
    if hours < 1 or hours > 24 * 90:
        raise InvalidRequestError("hours must be between 1 and 2160")
    summary = await _ctx(request).gateway.usage.summary(key_id=key_id, hours=hours)
    return {
        "hours": hours,
        "key_id": key_id,
        "requests": summary.requests,
        "prompt_tokens": summary.prompt_tokens,
        "completion_tokens": summary.completion_tokens,
        "cost_usd": str(summary.cost_usd),
        "by_model": [
            {
                "model": row.model,
                "requests": row.requests,
                "total_tokens": row.total_tokens,
                "cost_usd": str(row.cost_usd),
            }
            for row in summary.by_model
        ],
    }


async def _json_object(request: Request) -> dict[str, Any]:
    try:
        body: Any = await request.json()
    except Exception as exc:
        raise InvalidRequestError("Request body must be JSON") from exc
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object")
    return body


def _json(body: dict[str, Any]) -> bytes:
    import json

    return json.dumps(body).encode()
