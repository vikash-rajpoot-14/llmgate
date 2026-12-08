"""Wires settings to the objects that serve a request.

``build_context`` is the composition root: HTTP client, providers, router,
caches, key service, and ``GatewayService``. The lifespan and the tests
both call it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import httpx
from sqlalchemy.ext.asyncio import AsyncEngine

from llmgate.auth.budget import BudgetService
from llmgate.auth.keys import KeyService
from llmgate.auth.rate_limit import RateLimiter
from llmgate.auth.usage import UsageService
from llmgate.cache.embedder import Embedder, LocalEmbedder, ProviderEmbedder
from llmgate.cache.exact import ExactCache, TextRedis
from llmgate.cache.semantic import SemanticCache, VectorRedis
from llmgate.config import Settings
from llmgate.db.session import make_engine, make_session_factory
from llmgate.guardrails.injection import InjectionGuard, load_classifier
from llmgate.guardrails.pii import PiiRedactor
from llmgate.observability.langfuse import LangfuseClient
from llmgate.observability.metrics import GatewayMetrics
from llmgate.pricing import ModelPrice, load_prices
from llmgate.providers.anthropic import AnthropicProvider
from llmgate.providers.base import BaseProvider
from llmgate.providers.gemini import GeminiProvider
from llmgate.providers.openai import OpenAIProvider
from llmgate.routing.circuit import CircuitBreakerRegistry
from llmgate.routing.router import Router
from llmgate.routing.table import load_route_table
from llmgate.services.gateway import GatewayService


@dataclass
class AppContext:
    """The objects a request needs, hung off app.state.ctx.

    Tests build this with fakes. Lifespan builds it from the environment and closes what it opened.
    """

    settings: Settings
    engine: AsyncEngine
    text_redis: TextRedis
    vector_redis: VectorRedis
    http: httpx.AsyncClient
    metrics: GatewayMetrics
    gateway: GatewayService
    keys: KeyService
    owns_engine: bool = True
    owns_redis: bool = True
    owns_http: bool = True

    async def aclose(self) -> None:
        """Close clients this context created. Injected fakes are left to the test.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        if self.owns_http:
            await self.http.aclose()
        if self.owns_redis:
            await self.text_redis.aclose()
            if id(self.vector_redis) != id(self.text_redis):
                await self.vector_redis.aclose()
        if self.owns_engine:
            await self.engine.dispose()


async def build_context(
    settings: Settings,
    *,
    text_redis: TextRedis | None = None,
    vector_redis: VectorRedis | None = None,
    engine: AsyncEngine | None = None,
    http_client: httpx.AsyncClient | None = None,
    metrics: GatewayMetrics | None = None,
) -> AppContext:
    """Construct providers, caches, the router, and GatewayService.

    Args:
        settings: Process settings.
        text_redis: Override for tests. None opens redis.asyncio with decoded strings.
        vector_redis: Override for tests. None opens a binary Redis client.
        engine: Override for tests. None opens settings.database_url.
        http_client: Shared httpx client for providers and Langfuse.
        metrics: Override so tests can inspect one registry.

    Returns:
        AppContext. Call semantic_cache.setup before serving.

    Raises:
        Nothing.
    """
    owns_engine = engine is None
    owns_redis = text_redis is None
    owns_http = http_client is None
    if engine is None:
        engine = make_engine(settings.database_url)
    if text_redis is None:
        from redis.asyncio import Redis

        text_redis = cast(TextRedis, Redis.from_url(settings.redis_url, decode_responses=True))
    if vector_redis is None:
        from redis.asyncio import Redis

        vector_redis = cast(VectorRedis, Redis.from_url(settings.redis_url, decode_responses=False))
    if http_client is None:
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
    sessions = make_session_factory(engine)
    metric_set = metrics or GatewayMetrics()

    def _on_provider_error(provider: str, kind: str) -> None:
        metric_set.provider_errors.labels(provider=provider, kind=kind).inc()

    providers: dict[str, BaseProvider] = {
        "openai": OpenAIProvider(settings, http_client),
        "anthropic": AnthropicProvider(settings, http_client),
        "gemini": GeminiProvider(settings, http_client),
    }
    routes = load_route_table(settings)
    breakers = CircuitBreakerRegistry(settings)
    router = Router(settings, providers, routes, breakers, on_provider_error=_on_provider_error)
    prices = load_prices(settings.pricing_json)
    embedder = _embedder(settings, providers)
    exact = ExactCache(
        text_redis,
        prefix=settings.redis_prefix,
        ttl_seconds=settings.exact_cache_ttl_seconds,
        enabled=settings.cache_enabled,
    )
    semantic = SemanticCache(
        vector_redis,
        embedder,
        prefix=settings.redis_prefix,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
        threshold=settings.semantic_cache_threshold,
        dim=settings.semantic_cache_dim,
        enabled=settings.cache_enabled and settings.semantic_cache_enabled,
    )
    keys = KeyService(sessions)
    gateway = GatewayService(
        settings=settings,
        router=router,
        exact_cache=exact,
        semantic_cache=semantic,
        keys=keys,
        rate_limiter=RateLimiter(text_redis, prefix=settings.redis_prefix),
        budget=BudgetService(sessions),
        usage=UsageService(sessions),
        metrics=metric_set,
        langfuse=LangfuseClient(settings, http_client),
        pii=PiiRedactor(enabled=settings.pii_redaction_enabled),
        injection=InjectionGuard(
            load_classifier(settings.injection_classifier),
            policy=settings.injection_policy,
            threshold=settings.injection_threshold,
        ),
        prices=prices,
    )
    return AppContext(
        settings=settings,
        engine=engine,
        text_redis=text_redis,
        vector_redis=vector_redis,
        http=http_client,
        metrics=gateway.metrics,
        gateway=gateway,
        keys=keys,
        owns_engine=owns_engine,
        owns_redis=owns_redis,
        owns_http=owns_http,
    )


def _embedder(settings: Settings, providers: dict[str, BaseProvider]) -> Embedder:
    if settings.embedding_provider == "local":
        return LocalEmbedder(settings.semantic_cache_dim)
    provider = providers.get(settings.embedding_provider)
    if provider is None:
        return LocalEmbedder(settings.semantic_cache_dim)
    return ProviderEmbedder(provider, settings.semantic_embedding_model, settings.semantic_cache_dim)


def price_table(settings: Settings) -> dict[str, ModelPrice]:
    """Load the built-in prices plus LLMGATE_PRICING_JSON.

    Args:
        settings: Source of the optional JSON override.

    Returns:
        Map of model name to ModelPrice.

    Raises:
        ValueError when the JSON is not an object of price entries.
    """
    return load_prices(settings.pricing_json)
