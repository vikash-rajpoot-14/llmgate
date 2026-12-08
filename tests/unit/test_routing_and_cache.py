from __future__ import annotations

import pytest
from tests.conftest import make_settings
from tests.fakes import FakeRedis, FakeVectorRedis

from llmgate.cache.embedder import LocalEmbedder
from llmgate.cache.entry import CacheEntry
from llmgate.cache.exact import ExactCache
from llmgate.cache.semantic import SemanticCache, escape_tag, parse_search
from llmgate.config import Settings
from llmgate.errors import CircuitOpenError, RetryableProviderError
from llmgate.normalize import cache_eligibility, estimate_tokens, fingerprint
from llmgate.providers.base import ChatResult
from llmgate.routing.circuit import CircuitBreaker, CircuitState
from llmgate.routing.retry import backoff_seconds
from llmgate.routing.router import Router
from llmgate.routing.table import RouteTable, Target, load_route_table


def test_fingerprint_ignores_stream_and_estimates_tokens() -> None:
    left = fingerprint({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False})
    right = fingerprint({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert left == right
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert cache_eligibility({"n": 2}, None, enabled=True) == "skip"
    assert cache_eligibility({"temperature": 0.7}, None, enabled=True) == "skip"
    assert cache_eligibility({"temperature": 0}, "bypass", enabled=True) == "bypass"
    assert cache_eligibility({}, None, enabled=False) == "off"


def test_backoff_uses_equal_jitter() -> None:
    assert backoff_seconds(1, base=0.2, maximum=2, rng=lambda: 0) == pytest.approx(0.1)
    assert backoff_seconds(1, base=0.2, maximum=2, rng=lambda: 1) == pytest.approx(0.2)
    capped = backoff_seconds(10, base=0.2, maximum=2, rng=lambda: 0)
    assert capped == pytest.approx(1)


@pytest.mark.asyncio
async def test_circuit_opens_and_half_opens() -> None:
    clock = {"now": 0.0}
    breaker = CircuitBreaker(
        "openai",
        failure_threshold=2,
        recovery_seconds=10,
        half_open_max=1,
        clock=lambda: clock["now"],
    )
    await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.before_call()
    clock["now"] = 11
    await breaker.before_call()
    assert breaker.state is CircuitState.HALF_OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.before_call()
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    clock["now"] = 30
    await breaker.before_call()
    await breaker.record_success()
    assert breaker.state is CircuitState.CLOSED


def test_embedder_is_deterministic_and_ranks_similar_text() -> None:
    embedder = LocalEmbedder(64)
    first = embedder.embed_sync("the cat sat on the mat")
    again = embedder.embed_sync("the cat sat on the mat")
    other = embedder.embed_sync("municipal bond duration and convexity")
    assert first == again
    same = sum(a * b for a, b in zip(first, again, strict=False))
    different = sum(a * b for a, b in zip(first, other, strict=False))
    assert same > different


def test_route_table_falls_back_for_unknown_models() -> None:
    settings = make_settings(routes_json='{"models": {"demo": {"targets": [{"provider": "openai", "model": "demo"}]}}}')
    table = load_route_table(settings)
    assert table.resolve("demo") == (Target("openai", "demo"),)
    assert table.resolve("other") == (Target("openai", "other"),)


@pytest.mark.asyncio
async def test_exact_and_semantic_caches() -> None:
    redis = FakeRedis()
    exact = ExactCache(redis, prefix="llmgate", ttl_seconds=30, enabled=True)
    entry = CacheEntry("openai", {"ok": True}, 1, 2)
    assert await exact.get("abc") is None
    await exact.set("abc", entry)
    loaded = await exact.get("abc")
    assert loaded is not None
    assert loaded.payload == {"ok": True}
    assert redis.ttls["llmgate:exact:abc"] == 30
    redis.fail_get = True
    assert await exact.get("abc") is None

    embedder = LocalEmbedder(32)
    vectors = FakeVectorRedis()
    semantic = SemanticCache(
        vectors,
        embedder,
        prefix="llmgate",
        ttl_seconds=15,
        threshold=0.2,
        dim=32,
        enabled=True,
    )
    await semantic.setup()
    assert semantic.available
    await semantic.set("mock-chat", "the cat sat on the mat", entry)
    hit = await semantic.get("mock-chat", "the cat sat on a mat")
    assert hit is not None
    assert escape_tag("gpt-4o-mini") == r"gpt\-4o\-mini"
    assert parse_search([0]) is None
    parsed = parse_search([1, b"k", [b"payload", b'{"payload": {"a": 1}, "provider": "openai"}', b"dist", b"0.01"]])
    assert parsed is not None
    assert parsed[0] == pytest.approx(0.01)
    resp3 = parse_search(
        {
            b"total_results": 1,
            b"results": [{b"extra_attributes": {b"dist": b"0.02", b"payload": b"{}"}}],
        }
    )
    assert resp3 == (0.02, "{}")
    await semantic.setup()
    assert semantic.available
    vectors.fail = True
    await semantic.setup()
    assert not semantic.available


@pytest.mark.asyncio
async def test_router_retries_then_falls_back() -> None:
    class Scripted:
        name = "openai"
        configured = True

        def __init__(self, outcomes: list[object]) -> None:
            self.outcomes = outcomes
            self.calls = 0

        async def complete(
            self,
            body: dict[str, object],
            *,
            upstream_model: str,
            public_model: str,
            request_id: str,
        ) -> ChatResult:
            del body, upstream_model, public_model, request_id
            self.calls += 1
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            assert isinstance(outcome, ChatResult)
            return outcome

        async def embeddings(self, body: dict[str, object], *, upstream_model: str, public_model: str) -> ChatResult:
            del body, upstream_model, public_model
            raise AssertionError("not used")

        def stream(self, body: dict[str, object], *, upstream_model: str, public_model: str, request_id: str):  # type: ignore[no-untyped-def]
            del body, upstream_model, public_model, request_id
            raise AssertionError("not used")

    ok = ChatResult({"id": "1"}, "anthropic", "fallback", 1, 1)
    primary = Scripted(
        [
            RetryableProviderError("down", provider="openai"),
            RetryableProviderError("down", provider="openai"),
        ]
    )
    secondary = Scripted([ok])
    settings = make_settings(retry_max_attempts=2, retry_base_seconds=0, retry_max_seconds=0)
    sleeps: list[float] = []

    async def sleeper(delay: float) -> None:
        sleeps.append(delay)

    router = Router(
        settings,
        {"openai": primary, "anthropic": secondary},  # type: ignore[dict-item]
        RouteTable(
            {"demo": (Target("openai", "a"), Target("anthropic", "b"))},
            default_provider="openai",
        ),
        _breakers(settings),
        sleeper=sleeper,
        rng=lambda: 0,
    )
    result = await router.complete({"messages": []}, public_model="demo", request_id="req")
    assert result.provider == "anthropic"
    assert primary.calls == 2
    assert secondary.calls == 1
    assert sleeps


def _breakers(settings: Settings):  # type: ignore[no-untyped-def]
    from llmgate.routing.circuit import CircuitBreakerRegistry

    return CircuitBreakerRegistry(settings)
