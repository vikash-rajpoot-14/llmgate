"""Orchestrates one chat or embedding call from auth through the ledger.

This is the request pipeline. ``POST /v1/chat/completions`` in
``api/routes.py`` only parses JSON and calls ``GatewayService.chat``.
The steps inside ``chat`` are the order to walk in an interview:

1. Validate the body.
2. Authenticate the virtual key, allowlist, and budget.
3. Score the original text for prompt injection.
4. Reserve RPM and an estimated TPM charge.
5. Redact PII on a copy of the messages.
6. Look up the exact cache, then the semantic cache.
7. On a miss, call ``Router`` (retries, circuit breaker, fallbacks).
8. Optionally restore PII, store the cache, charge completion tokens.
9. ``_finish`` writes usage, cost, metrics, and the Langfuse metadata.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

from pydantic import ValidationError
from starlette.responses import JSONResponse, Response, StreamingResponse

from llmgate.auth.budget import BudgetService
from llmgate.auth.keys import KeyInfo, KeyService, model_allowed
from llmgate.auth.rate_limit import RateLimiter
from llmgate.auth.usage import UsageService
from llmgate.cache.entry import CacheEntry
from llmgate.cache.exact import ExactCache
from llmgate.cache.semantic import SemanticCache
from llmgate.config import Settings
from llmgate.errors import (
    AuthenticationError,
    GatewayError,
    InjectionBlockedError,
    InvalidRequestError,
    ModelNotAllowedError,
    RateLimitError,
    error_payload,
)
from llmgate.guardrails.injection import InjectionGuard
from llmgate.guardrails.pii import PiiRedactor, restore_payload, restore_text
from llmgate.logging import get_logger
from llmgate.normalize import (
    cache_eligibility,
    embedding_input_text,
    estimate_tokens,
    fingerprint,
    messages_text,
)
from llmgate.observability.langfuse import LangfuseClient
from llmgate.observability.metrics import GatewayMetrics
from llmgate.pricing import ModelPrice, usage_cost
from llmgate.providers.base import StreamChunk
from llmgate.providers.format import chat_chunk, dump_sse, usage_dict
from llmgate.routing.router import Router
from llmgate.schemas import ChatCompletionRequest, EmbeddingRequest

logger = get_logger()


class GatewayService:
    """Runs the chat and embedding pipelines against the wired dependencies.

    The route layer does not know about providers. This class does.
    """

    def __init__(
        self,
        settings: Settings,
        router: Router,
        exact_cache: ExactCache,
        semantic_cache: SemanticCache,
        keys: KeyService,
        rate_limiter: RateLimiter,
        budget: BudgetService,
        usage: UsageService,
        metrics: GatewayMetrics,
        langfuse: LangfuseClient,
        pii: PiiRedactor,
        injection: InjectionGuard,
        prices: dict[str, ModelPrice],
    ) -> None:
        self.settings = settings
        self.router = router
        self.exact_cache = exact_cache
        self.semantic_cache = semantic_cache
        self.keys = keys
        self.rate_limiter = rate_limiter
        self.budget = budget
        self.usage = usage
        self.metrics = metrics
        self.langfuse = langfuse
        self.pii = pii
        self.injection = injection
        self.prices = prices

    async def chat(
        self,
        *,
        body: dict[str, Any],
        api_key: str | None,
        cache_header: str | None,
        request_id: str,
    ) -> Response:
        """Run one chat completion and return a JSON or SSE response.

        Args:
            body: Raw JSON object from the client, OpenAI chat shape.
            api_key: Bearer token, or None when the header is missing.
            cache_header: Value of ``X-LLMGate-Cache``, if the client sent one.
            request_id: Id already chosen by the middleware.

        Returns:
            ``JSONResponse`` or ``StreamingResponse`` with gateway headers.

        Raises:
            GatewayError: Auth, budget, injection, rate limit, or provider failure.
            The API layer turns that into the OpenAI error envelope.
        """
        started = time.perf_counter()
        # 1. Shape check. Extra fields stay in ``body`` so the OpenAI adapter can forward them.
        parsed = _parse_chat(body)
        # 2. Key hash lookup, model allowlist, and the pre-call budget check.
        key = await self._authorize(api_key, parsed.model)
        # 3. Injection sees the original text, before placeholders replace emails and such.
        original_text = messages_text(body.get("messages"))
        verdict = await self.injection.inspect(original_text)
        if self.injection.policy == "block" and verdict.reasons:
            raise InjectionBlockedError("Request blocked by the prompt-injection policy")
        injection_header = "flagged" if verdict.reasons else None
        # 4. RPM costs 1. TPM reserves a chars/4 estimate; completion tokens are charged later.
        prompt_estimate = estimate_tokens(original_text)
        await self._limit(key, prompt_estimate)
        # 5. Redact a copy. The cache fingerprint below still uses the original body.
        redacted_messages, pii_map = self.pii.redact_messages(_messages(body))
        eligibility = cache_eligibility(body, cache_header, enabled=self.settings.cache_enabled)
        # Exact key: sha256 of model, messages, sampling params. ``stream`` is excluded.
        digest = fingerprint(body)
        if eligibility == "use":
            cached = await self._read_cache(parsed.model, original_text, digest, tools=bool(body.get("tools")))
            if cached is not None:
                entry, cache_status = cached
                await self._after_cache_hit(key, entry)
                await self._finish(
                    request_id=request_id,
                    key=key,
                    model=parsed.model,
                    provider=entry.provider,
                    prompt_tokens=entry.prompt_tokens or prompt_estimate,
                    completion_tokens=entry.completion_tokens,
                    cache_status=cache_status,
                    started=started,
                    cost=Decimal("0"),
                    status_code=200,
                )
                headers = _headers(
                    request_id=request_id,
                    cache=cache_status,
                    provider=entry.provider,
                    injection=injection_header,
                    key=key,
                )
                if parsed.stream:
                    return StreamingResponse(
                        _replay(entry.payload, request_id),
                        media_type="text/event-stream",
                        headers=headers,
                    )
                return JSONResponse(entry.payload, headers=headers)

        # 7. Provider sees redacted messages. The client-facing model name stays on the response.
        upstream = dict(body)
        upstream["messages"] = redacted_messages
        cache_status = eligibility if eligibility in {"bypass", "off", "skip"} else "miss"
        # Placeholders can split across SSE chunks, so restore buffers the whole answer first.
        if parsed.stream and self.settings.pii_restore_in_response and pii_map:
            return await self._buffered_stream(
                upstream=upstream,
                public_model=parsed.model,
                request_id=request_id,
                key=key,
                pii_map=pii_map,
                prompt_estimate=prompt_estimate,
                cache_status=cache_status,
                eligibility=eligibility,
                digest=digest,
                original_text=original_text,
                started=started,
                injection_header=injection_header,
            )
        if parsed.stream:
            stream = self.router.stream(upstream, public_model=parsed.model, request_id=request_id)
            # Pull the first event before sending headers so a total failure is still JSON.
            first = await _prime(stream)
            provider_name = first.provider if first is not None and first.provider else "stream"
            generator = self._forward_stream(
                stream,
                first,
                provider_name=provider_name,
                key=key,
                model=parsed.model,
                request_id=request_id,
                prompt_estimate=prompt_estimate,
                cache_status=cache_status,
                eligibility=eligibility,
                digest=digest,
                original_text=original_text,
                started=started,
            )
            return StreamingResponse(
                generator,
                media_type="text/event-stream",
                headers=_headers(
                    request_id=request_id,
                    cache=cache_status,
                    provider=provider_name,
                    injection=injection_header,
                    key=key,
                ),
            )
        result = await self.router.complete(upstream, public_model=parsed.model, request_id=request_id)
        payload = result.payload
        if self.settings.pii_restore_in_response and pii_map:
            payload = restore_payload(payload, pii_map)
        prompt_tokens = result.prompt_tokens or prompt_estimate
        completion_tokens = result.completion_tokens
        if completion_tokens == 0:
            completion_tokens = estimate_tokens(_assistant_text(payload))
        # List-price estimate, not a provider invoice. Cache hits pass cost 0 into _finish.
        cost = usage_cost(parsed.model, prompt_tokens, completion_tokens, self.prices)
        entry = CacheEntry(
            provider=result.provider,
            payload=payload,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        if eligibility == "use":
            await self._write_cache(digest, parsed.model, original_text, entry, tools=bool(body.get("tools")))
        if key is not None:
            await self.rate_limiter.charge_tokens(key.id, tpm_limit=key.tpm_limit, token_cost=completion_tokens)
        await self._finish(
            request_id=request_id,
            key=key,
            model=parsed.model,
            provider=result.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_status=cache_status,
            started=started,
            cost=cost,
            status_code=200,
        )
        return JSONResponse(
            payload,
            headers=_headers(
                request_id=request_id,
                cache=cache_status,
                provider=result.provider,
                injection=injection_header,
                key=key,
            ),
        )

    async def embeddings(
        self,
        *,
        body: dict[str, Any],
        api_key: str | None,
        cache_header: str | None,
        request_id: str,
    ) -> Response:
        """Run the embeddings pipeline: auth, budget, TPM reserve, redact, exact cache, provider, ledger.

        Args:
            body: Raw JSON.
            api_key: Bearer secret or None.
            cache_header: X-LLMGate-Cache or None.
            request_id: From middleware.

        Returns:
            JSONResponse with the embedding list.

        Raises:
            GatewayError on auth, budget, rate limit, or provider failure. Injection is not applied.
        """
        started = time.perf_counter()
        parsed = _parse_embedding(body)
        key = await self._authorize(api_key, parsed.model)
        text = embedding_input_text(body.get("input"))
        prompt_estimate = estimate_tokens(text)
        await self._limit(key, prompt_estimate)
        redacted, _mapping = self.pii.redact_text(text) if isinstance(body.get("input"), str) else (text, {})
        upstream = dict(body)
        if isinstance(body.get("input"), str):
            upstream["input"] = redacted
        eligibility = cache_eligibility(
            {"model": parsed.model, "input": body.get("input"), "temperature": 0, "seed": 1},
            cache_header,
            enabled=self.settings.cache_enabled,
        )
        digest = fingerprint({"model": parsed.model, "input": body.get("input"), "dimensions": body.get("dimensions")})
        if eligibility == "use":
            cached = await self.exact_cache.get(digest)
            if cached is not None:
                await self._finish(
                    request_id=request_id,
                    key=key,
                    model=parsed.model,
                    provider=cached.provider,
                    prompt_tokens=cached.prompt_tokens or prompt_estimate,
                    completion_tokens=0,
                    cache_status="hit",
                    started=started,
                    cost=Decimal("0"),
                    status_code=200,
                )
                return JSONResponse(
                    cached.payload,
                    headers=_headers(request_id=request_id, cache="hit", provider=cached.provider, key=key),
                )
        result = await self.router.embeddings(upstream, public_model=parsed.model)
        prompt_tokens = result.prompt_tokens or prompt_estimate
        cost = usage_cost(parsed.model, prompt_tokens, 0, self.prices)
        entry = CacheEntry(
            provider=result.provider,
            payload=result.payload,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
        )
        if eligibility == "use":
            await self.exact_cache.set(digest, entry)
        await self._finish(
            request_id=request_id,
            key=key,
            model=parsed.model,
            provider=result.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            cache_status="miss" if eligibility == "use" else eligibility,
            started=started,
            cost=cost,
            status_code=200,
        )
        return JSONResponse(
            result.payload,
            headers=_headers(
                request_id=request_id,
                cache="miss" if eligibility == "use" else eligibility,
                provider=result.provider,
                key=key,
            ),
        )

    async def _buffered_stream(
        self,
        *,
        upstream: dict[str, Any],
        public_model: str,
        request_id: str,
        key: KeyInfo | None,
        pii_map: dict[str, str],
        prompt_estimate: int,
        cache_status: str,
        eligibility: str,
        digest: str,
        original_text: str,
        started: float,
        injection_header: str | None,
    ) -> Response:
        chunks: list[StreamChunk] = []
        async for chunk in self.router.stream(upstream, public_model=public_model, request_id=request_id):
            chunks.append(chunk)
        provider = "stream"
        prompt_tokens = 0
        completion_tokens = 0
        parts: list[str] = []
        for chunk in chunks:
            if chunk.provider:
                provider = chunk.provider
            if chunk.text_delta:
                parts.append(chunk.text_delta)
            if chunk.prompt_tokens:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens:
                completion_tokens = chunk.completion_tokens
        content = restore_text("".join(parts), pii_map)
        prompt_tokens = prompt_tokens or prompt_estimate
        completion_tokens = completion_tokens or estimate_tokens(content)
        payload = {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "model": public_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": usage_dict(prompt_tokens, completion_tokens),
        }
        entry = CacheEntry(provider, payload, prompt_tokens, completion_tokens)
        if eligibility == "use":
            await self._write_cache(digest, public_model, original_text, entry, tools=False)
        cost = usage_cost(public_model, prompt_tokens, completion_tokens, self.prices)
        if key is not None:
            await self.rate_limiter.charge_tokens(key.id, tpm_limit=key.tpm_limit, token_cost=completion_tokens)
        await self._finish(
            request_id=request_id,
            key=key,
            model=public_model,
            provider=provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_status=cache_status,
            started=started,
            cost=cost,
            status_code=200,
        )
        return StreamingResponse(
            _replay(payload, request_id),
            media_type="text/event-stream",
            headers=_headers(
                request_id=request_id,
                cache=cache_status,
                provider=provider,
                injection=injection_header,
                key=key,
            ),
        )

    async def _forward_stream(
        self,
        stream: AsyncIterator[StreamChunk],
        first: StreamChunk | None,
        *,
        provider_name: str,
        key: KeyInfo | None,
        model: str,
        request_id: str,
        prompt_estimate: int,
        cache_status: str,
        eligibility: str,
        digest: str,
        original_text: str,
        started: float,
    ) -> AsyncIterator[bytes]:
        prompt_tokens = 0
        completion_tokens = 0
        parts: list[str] = []

        async def consume(chunk: StreamChunk) -> bytes:
            nonlocal prompt_tokens, completion_tokens
            if chunk.text_delta:
                parts.append(chunk.text_delta)
            if chunk.prompt_tokens:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens:
                completion_tokens = chunk.completion_tokens
            return dump_sse(chunk.data)

        try:
            if first is not None:
                yield await consume(first)
            async for chunk in stream:
                yield await consume(chunk)
        finally:
            content = "".join(parts)
            prompt_tokens = prompt_tokens or prompt_estimate
            completion_tokens = completion_tokens or estimate_tokens(content)
            provider = provider_name
            payload = {
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_dict(prompt_tokens, completion_tokens),
            }
            entry = CacheEntry(provider, payload, prompt_tokens, completion_tokens)
            if eligibility == "use" and content:
                await self._write_cache(digest, model, original_text, entry, tools=False)
            cost = usage_cost(model, prompt_tokens, completion_tokens, self.prices)
            if key is not None:
                try:
                    await self.rate_limiter.charge_tokens(key.id, tpm_limit=key.tpm_limit, token_cost=completion_tokens)
                except Exception:
                    logger.warning("token charge failed", request_id=request_id)
            await self._finish(
                request_id=request_id,
                key=key,
                model=model,
                provider=provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_status=cache_status,
                started=started,
                cost=cost,
                status_code=200,
            )

    async def _read_cache(
        self,
        model: str,
        text: str,
        digest: str,
        *,
        tools: bool,
    ) -> tuple[CacheEntry, str] | None:
        exact = await self.exact_cache.get(digest)
        if exact is not None:
            return exact, "hit"
        if tools or not self.settings.semantic_cache_enabled:
            return None
        semantic = await self.semantic_cache.get(model, text)
        if semantic is None:
            return None
        return semantic, "semantic"

    async def _write_cache(
        self,
        digest: str,
        model: str,
        text: str,
        entry: CacheEntry,
        *,
        tools: bool,
    ) -> None:
        await self.exact_cache.set(digest, entry)
        if tools or not self.settings.semantic_cache_enabled:
            return
        await self.semantic_cache.set(model, text, entry)

    async def _after_cache_hit(self, key: KeyInfo | None, entry: CacheEntry) -> None:
        if key is None:
            return
        await self.rate_limiter.charge_tokens(
            key.id,
            tpm_limit=key.tpm_limit,
            token_cost=entry.completion_tokens,
        )

    async def _authorize(self, raw: str | None, model: str) -> KeyInfo | None:
        if not self.settings.auth_enabled:
            return None
        if not raw:
            raise AuthenticationError("Missing API key")
        key = await self.keys.authenticate(raw)
        if key is None:
            raise AuthenticationError("Invalid API key")
        if not model_allowed(key, model):
            raise ModelNotAllowedError(f"API key is not allowed to call {model}")
        await self.budget.ensure_within_budget(key.id)
        return key

    async def _limit(self, key: KeyInfo | None, prompt_estimate: int) -> None:
        if key is None:
            return
        await self.rate_limiter.consume(
            key.id,
            rpm_limit=key.rpm_limit,
            tpm_limit=key.tpm_limit,
            token_cost=max(prompt_estimate, 1),
        )

    async def _finish(
        self,
        *,
        request_id: str,
        key: KeyInfo | None,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_status: str,
        started: float,
        cost: Decimal,
        status_code: int,
    ) -> None:
        # Accounting runs after the answer exists. A ledger failure is logged, not turned into a 500,
        # because the provider call already happened and the client should still get the text.
        latency_ms = (time.perf_counter() - started) * 1000
        self.metrics.requests.labels(
            model=model,
            provider=provider or "none",
            status=str(status_code),
            cache=cache_status,
        ).inc()
        self.metrics.latency.labels(model=model, cache=cache_status).observe(latency_ms / 1000)
        if prompt_tokens:
            self.metrics.tokens.labels(model=model, direction="prompt").inc(prompt_tokens)
        if completion_tokens:
            self.metrics.tokens.labels(model=model, direction="completion").inc(completion_tokens)
        if cost > 0:
            self.metrics.cost.labels(model=model).inc(float(cost))
        for name, state in self.router.breakers.snapshot().items():
            self.metrics.circuit.labels(provider=name).set(1 if state == "open" else 0)
        try:
            await self.usage.record(
                request_id=request_id,
                api_key_id=None if key is None else key.id,
                model=model,
                provider=provider or "none",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                latency_ms=latency_ms,
                cache_status=cache_status,
                status_code=status_code,
            )
            if cost > 0 and key is not None:
                await self.budget.charge(key.id, cost)
        except Exception:
            logger.warning("usage ledger write failed", request_id=request_id)
        await self.langfuse.record(
            request_id=request_id,
            model=model,
            provider=provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            cache_status=cache_status,
            key_prefix=None if key is None else key.prefix,
        )
        logger.info(
            "request.completed",
            model=model,
            provider=provider,
            cache=cache_status,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            key_prefix=None if key is None else key.prefix,
        )


def _parse_chat(body: dict[str, Any]) -> ChatCompletionRequest:
    try:
        parsed = ChatCompletionRequest.model_validate(body)
    except ValidationError as exc:
        raise InvalidRequestError(_validation_message(exc)) from exc
    if not parsed.model.strip():
        raise InvalidRequestError("model is required")
    return parsed


def _parse_embedding(body: dict[str, Any]) -> EmbeddingRequest:
    try:
        parsed = EmbeddingRequest.model_validate(body)
    except ValidationError as exc:
        raise InvalidRequestError(_validation_message(exc)) from exc
    if not parsed.model.strip():
        raise InvalidRequestError("model is required")
    return parsed


def _validation_message(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid request"
    location = ".".join(str(part) for part in errors[0].get("loc", ()))
    message = str(errors[0].get("msg", "invalid request"))
    return f"{location}: {message}" if location else message


def _messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return []
    return [message for message in messages if isinstance(message, dict)]


def _assistant_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def _headers(
    *,
    request_id: str,
    cache: str,
    provider: str,
    key: KeyInfo | None,
    injection: str | None = None,
) -> dict[str, str]:
    headers = {
        "X-Request-Id": request_id,
        "X-LLMGate-Cache": cache,
        "X-LLMGate-Provider": provider,
    }
    if injection:
        headers["X-LLMGate-Injection"] = injection
    if key is not None:
        headers["X-RateLimit-Limit-Requests"] = str(key.rpm_limit)
        headers["X-RateLimit-Limit-Tokens"] = str(key.tpm_limit)
    return headers


async def _prime(stream: AsyncIterator[StreamChunk]) -> StreamChunk | None:
    try:
        return await stream.__anext__()
    except StopAsyncIteration:
        return None


async def _replay(payload: dict[str, Any], request_id: str) -> AsyncIterator[bytes]:
    model = str(payload.get("model") or "")
    content = _assistant_text(payload)
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
    yield dump_sse(chat_chunk(request_id=request_id, model=model, delta={"role": "assistant"}, finish_reason=None))
    if content:
        yield dump_sse(chat_chunk(request_id=request_id, model=model, delta={"content": content}, finish_reason=None))
    yield dump_sse(chat_chunk(request_id=request_id, model=model, delta={}, finish_reason="stop", usage=usage))
    yield dump_sse(None)


def note_error(metrics: GatewayMetrics, *, model: str, status_code: int) -> None:
    """Count a rejected request on the Prometheus counter. The exception handler calls this.

    Args:
        metrics: Process registry.
        model: Model string or unknown.
        status_code: HTTP status.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    metrics.requests.labels(model=model or "unknown", provider="none", status=str(status_code), cache="none").inc()


def public_error(exc: GatewayError) -> JSONResponse:
    """Render a GatewayError as JSON and set Retry-After on 429.

    Args:
        exc: Error raised by the pipeline.

    Returns:
        JSONResponse with the OpenAI error envelope.

    Raises:
        Nothing.
    """
    headers: dict[str, str] = {}
    if isinstance(exc, RateLimitError):
        headers["Retry-After"] = str(max(1, int(exc.retry_after)))
    return JSONResponse(error_payload(exc), status_code=exc.status_code, headers=headers)
