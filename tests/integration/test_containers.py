"""Redis and Postgres checks that need a Docker daemon."""

from __future__ import annotations

import asyncio

import pytest

from llmgate.auth.keys import KeyService
from llmgate.auth.rate_limit import RateLimiter
from llmgate.cache.embedder import LocalEmbedder
from llmgate.cache.entry import CacheEntry
from llmgate.cache.semantic import SemanticCache
from llmgate.config import reset_settings_cache
from llmgate.db.migrate import upgrade_database
from llmgate.db.session import make_engine, make_session_factory
from llmgate.errors import RateLimitError


@pytest.fixture(scope="session")
def docker_ready() -> None:
    docker = pytest.importorskip("docker")
    try:
        client = docker.from_env()
        client.ping()
    except Exception as exc:
        pytest.skip(f"Docker daemon is not available: {exc}")


@pytest.mark.integration
def test_postgres_migration_and_key(docker_ready: None, monkeypatch: pytest.MonkeyPatch) -> None:
    del docker_ready
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(
        "postgres:16-alpine",
        username="llmgate",
        password="llmgate",
        dbname="llmgate",
        driver=None,
    ) as postgres:
        url = postgres.get_connection_url().replace("postgresql://", "postgresql+asyncpg://", 1)
        monkeypatch.setenv("LLMGATE_DATABASE_URL", url)
        monkeypatch.setenv("LLMGATE_ADMIN_TOKEN", "integration-token")
        reset_settings_cache()
        try:
            upgrade_database()
            asyncio.run(_insert_key(url))
        finally:
            reset_settings_cache()


async def _insert_key(url: str) -> None:
    engine = make_engine(url)
    factory = make_session_factory(engine)
    keys = KeyService(factory)
    info, raw = await keys.create(
        name="integration",
        rpm_limit=10,
        tpm_limit=1000,
        budget_usd=None,
        models=["gpt-4o-mini"],
    )
    loaded = await keys.authenticate(raw)
    assert loaded is not None
    assert loaded.id == info.id
    assert await keys.revoke(info.id)
    assert await keys.authenticate(raw) is None
    await engine.dispose()


@pytest.mark.integration
def test_redis_token_bucket_and_semantic_index(docker_ready: None) -> None:
    del docker_ready
    from testcontainers.community.redis import RedisContainer

    with RedisContainer("redis:7-alpine") as redis:
        host = redis.get_container_host_ip()
        port = redis.get_exposed_port(6379)
        asyncio.run(_bucket(f"redis://{host}:{port}/0"))

    with RedisContainer("redis/redis-stack-server:7.4.0-v1") as stack:
        host = stack.get_container_host_ip()
        port = stack.get_exposed_port(6379)
        asyncio.run(_semantic(f"redis://{host}:{port}/0"))


async def _bucket(url: str) -> None:
    from redis.asyncio import Redis

    client = Redis.from_url(url, decode_responses=True)
    clock = {"now": 10_000.0}
    limiter = RateLimiter(client, prefix="it", clock=lambda: clock["now"])
    await limiter.consume("user", rpm_limit=1, tpm_limit=50, token_cost=5)
    with pytest.raises(RateLimitError):
        await limiter.consume("user", rpm_limit=1, tpm_limit=50, token_cost=1)
    clock["now"] += 61
    await limiter.consume("user", rpm_limit=1, tpm_limit=50, token_cost=1)
    await client.aclose()


async def _semantic(url: str) -> None:
    from redis.asyncio import Redis

    client = Redis.from_url(url, decode_responses=False)
    cache = SemanticCache(
        client,
        LocalEmbedder(32),
        prefix="it",
        ttl_seconds=60,
        threshold=0.2,
        dim=32,
        enabled=True,
    )
    await cache.setup()
    assert cache.available
    entry = CacheEntry("openai", {"choices": [{"message": {"content": "cached"}}]}, 2, 2)
    await cache.set("mock-chat", "the cat sat on the mat", entry)
    # RediSearch indexing is not always visible on the same tick.
    found = None
    for _ in range(10):
        found = await cache.get("mock-chat", "the cat sat on the mat")
        if found is not None:
            break
        await asyncio.sleep(0.1)
    assert found is not None
    assert found.payload["choices"][0]["message"]["content"] == "cached"
    await client.aclose()
