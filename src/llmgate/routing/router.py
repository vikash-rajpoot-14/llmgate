"""Try each configured target, with retries and a circuit breaker."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, TypeVar

from llmgate.config import Settings
from llmgate.errors import (
    AllProvidersFailed,
    CircuitOpenError,
    NonRetryableProviderError,
    RetryableProviderError,
)
from llmgate.providers.base import BaseProvider, ChatResult, EmbeddingResult, StreamChunk
from llmgate.routing.circuit import CircuitBreaker, CircuitBreakerRegistry
from llmgate.routing.retry import backoff_seconds
from llmgate.routing.table import RouteTable

Sleeper = Callable[[float], Awaitable[None]]
T = TypeVar("T")


class Router:
    def __init__(
        self,
        settings: Settings,
        providers: Mapping[str, BaseProvider],
        routes: RouteTable,
        breakers: CircuitBreakerRegistry,
        sleeper: Sleeper | None = None,
        rng: Callable[[], float] | None = None,
        on_provider_error: Callable[[str, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.providers = providers
        self.routes = routes
        self.breakers = breakers
        self.sleeper = sleeper or asyncio.sleep
        self.rng = rng or random.random
        self.on_provider_error = on_provider_error or (lambda _provider, _kind: None)

    async def complete(
        self,
        body: dict[str, Any],
        *,
        public_model: str,
        request_id: str,
    ) -> ChatResult:
        errors: list[str] = []
        targets = self.routes.resolve(public_model)
        for index, target in enumerate(targets):
            provider = self.providers.get(target.provider)
            if provider is None or not provider.configured:
                errors.append(f"{target.provider} is not configured")
                continue
            breaker = self.breakers.for_provider(target.provider)
            last = index == len(targets) - 1
            upstream_model = target.model
            chosen = provider

            async def call_complete(
                chosen: BaseProvider = chosen,
                upstream_model: str = upstream_model,
            ) -> ChatResult:
                return await chosen.complete(
                    body,
                    upstream_model=upstream_model,
                    public_model=public_model,
                    request_id=request_id,
                )

            try:
                return await self._retry(call_complete, breaker)
            except CircuitOpenError as exc:
                errors.append(exc.message)
            except RetryableProviderError as exc:
                errors.append(f"{target.provider}: {exc.message}")
            except NonRetryableProviderError as exc:
                if exc.code != "not_supported" and (last or exc.status_code in {400, 422}):
                    raise
                if last:
                    raise
                errors.append(f"{target.provider}: {exc.message}")
        raise AllProvidersFailed(errors)

    async def embeddings(
        self,
        body: dict[str, Any],
        *,
        public_model: str,
    ) -> EmbeddingResult:
        errors: list[str] = []
        targets = self.routes.resolve(public_model)
        for index, target in enumerate(targets):
            provider = self.providers.get(target.provider)
            if provider is None or not provider.configured:
                errors.append(f"{target.provider} is not configured")
                continue
            breaker = self.breakers.for_provider(target.provider)
            last = index == len(targets) - 1
            upstream_model = target.model
            chosen = provider

            async def call_embeddings(
                chosen: BaseProvider = chosen,
                upstream_model: str = upstream_model,
            ) -> EmbeddingResult:
                return await chosen.embeddings(
                    body,
                    upstream_model=upstream_model,
                    public_model=public_model,
                )

            try:
                return await self._retry(call_embeddings, breaker)
            except CircuitOpenError as exc:
                errors.append(exc.message)
            except RetryableProviderError as exc:
                errors.append(f"{target.provider}: {exc.message}")
            except NonRetryableProviderError as exc:
                if exc.code != "not_supported" and (last or exc.status_code in {400, 422}):
                    raise
                if last:
                    raise
                errors.append(f"{target.provider}: {exc.message}")
        raise AllProvidersFailed(errors)

    async def stream(
        self,
        body: dict[str, Any],
        *,
        public_model: str,
        request_id: str,
    ) -> AsyncIterator[StreamChunk]:
        errors: list[str] = []
        targets = self.routes.resolve(public_model)
        for target in targets:
            provider = self.providers.get(target.provider)
            if provider is None or not provider.configured:
                errors.append(f"{target.provider} is not configured")
                continue
            breaker = self.breakers.for_provider(target.provider)
            yielded = False
            attempt = 0
            while True:
                try:
                    await breaker.before_call()
                except CircuitOpenError as exc:
                    errors.append(exc.message)
                    break
                try:
                    async for chunk in provider.stream(
                        body,
                        upstream_model=target.model,
                        public_model=public_model,
                        request_id=request_id,
                    ):
                        if not yielded:
                            await breaker.record_success()
                            yielded = True
                        chunk.provider = provider.name
                        yield chunk
                    if not yielded:
                        await breaker.record_success()
                    return
                except NonRetryableProviderError:
                    await breaker.record_success()
                    raise
                except RetryableProviderError as exc:
                    self.on_provider_error(provider.name, "retryable")
                    await breaker.record_failure()
                    if yielded:
                        raise
                    attempt += 1
                    if attempt >= self.settings.retry_max_attempts:
                        errors.append(f"{target.provider}: {exc.message}")
                        break
                    await self.sleeper(
                        backoff_seconds(
                            attempt,
                            base=self.settings.retry_base_seconds,
                            maximum=self.settings.retry_max_seconds,
                            rng=self.rng,
                        )
                    )
        raise AllProvidersFailed(errors)

    async def _retry(self, call: Callable[[], Awaitable[T]], breaker: CircuitBreaker) -> T:
        attempt = 0
        while True:
            await breaker.before_call()
            try:
                result = await call()
            except NonRetryableProviderError:
                await breaker.record_success()
                raise
            except RetryableProviderError:
                self.on_provider_error(breaker.name, "retryable")
                await breaker.record_failure()
                attempt += 1
                if attempt >= self.settings.retry_max_attempts:
                    raise
                await self.sleeper(
                    backoff_seconds(
                        attempt,
                        base=self.settings.retry_base_seconds,
                        maximum=self.settings.retry_max_seconds,
                        rng=self.rng,
                    )
                )
                continue
            else:
                await breaker.record_success()
                return result
