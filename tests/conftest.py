"""Shared app factory for API tests."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine
from tests.fakes import FakeRedis, FakeVectorRedis

from llmgate.api.app import create_app
from llmgate.config import Settings
from llmgate.context import AppContext, build_context
from llmgate.db.session import create_schema, make_engine


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "log_level": "WARNING",
        "auth_enabled": False,
        "admin_token": "admin-test-token",
        "database_url": "sqlite+aiosqlite://",
        "redis_url": "redis://localhost:6379/0",
        "openai_api_key": "test-openai",
        "openai_base_url": "https://openai.test/v1",
        "anthropic_api_key": "test-anthropic",
        "anthropic_base_url": "https://anthropic.test",
        "gemini_api_key": "test-gemini",
        "gemini_base_url": "https://gemini.test",
        "cache_enabled": True,
        "semantic_cache_enabled": True,
        "semantic_cache_threshold": 0.5,
        "pii_redaction_enabled": True,
        "pii_restore_in_response": False,
        "injection_policy": "block",
        "retry_max_attempts": 2,
        "retry_base_seconds": 0.0,
        "retry_max_seconds": 0.0,
        "run_migrations": False,
        "otel_enabled": False,
        "langfuse_enabled": False,
        "routes_json": "",
        "routes_path": "config/routes.json",
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


@dataclass
class GatewayHarness:
    client: AsyncClient
    ctx: AppContext
    redis: FakeRedis
    vectors: FakeVectorRedis
    engine: AsyncEngine
    http: httpx.AsyncClient


@pytest.fixture
async def gateway() -> AsyncIterator[GatewayHarness]:
    async for harness in _harness():
        yield harness


@pytest.fixture
async def authed_gateway() -> AsyncIterator[GatewayHarness]:
    async for harness in _harness(auth_enabled=True):
        yield harness


async def _harness(**overrides: object) -> AsyncIterator[GatewayHarness]:
    settings = make_settings(**overrides)
    engine = make_engine(settings.database_url)
    await create_schema(engine)
    redis = FakeRedis()
    vectors = FakeVectorRedis()
    http = httpx.AsyncClient()
    ctx = await build_context(
        settings,
        text_redis=redis,
        vector_redis=vectors,
        engine=engine,
        http_client=http,
    )
    await ctx.gateway.semantic_cache.setup()
    app = create_app(settings, context=ctx)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield GatewayHarness(client, ctx, redis, vectors, engine, http)
    await http.aclose()
    await engine.dispose()


def chat_upstream(content: str = "mock:hello") -> dict[str, object]:
    return {
        "id": "chatcmpl-upstream",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
    }


@pytest.fixture
def anyio_backend() -> Iterator[str]:
    yield "asyncio"
