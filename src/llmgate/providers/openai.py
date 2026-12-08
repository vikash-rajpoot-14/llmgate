"""OpenAI adapter. The wire format is already the public schema.

Used for real OpenAI and for the Compose mock, which speaks the same paths.
Streaming is passed through: each SSE JSON object is re-stamped with the
public model name and ``chatcmpl-{request_id}``. ``stream_options.include_usage``
asks the upstream for a final usage chunk so the ledger is not stuck with
the character estimate.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llmgate.config import Settings
from llmgate.normalize import estimate_tokens
from llmgate.providers.base import BaseProvider, ChatResult, EmbeddingResult, StreamChunk
from llmgate.providers.http import json_object, map_transport, raise_for_status
from llmgate.providers.sse import iter_sse_data


class OpenAIProvider(BaseProvider):
    """Talks to /v1/chat/completions and /v1/embeddings.

    configured is false without an API key, which also disables the Compose mock until LLMGATE_OPENAI_API_KEY is set.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        super().__init__("openai", configured=bool(settings.openai_api_key))
        self._settings = settings
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._settings.openai_api_key}",
            "Content-Type": "application/json",
        }

    def _url(self, path: str) -> str:
        return self._settings.openai_base_url.rstrip("/") + path

    async def complete(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
        request_id: str,
    ) -> ChatResult:
        """POST the chat body and rewrite model plus id on the JSON.

        Args:
            body: Forwarded after null fields are dropped.
            upstream_model: Replaces body model.
            public_model: Written back onto the response.
            request_id: chatcmpl id suffix.

        Returns:
            ChatResult. Token counts come from usage, or a character estimate of the assistant text.

        Raises:
            RetryableProviderError or NonRetryableProviderError.
        """
        payload = _forward_body(body, upstream_model, stream=False)
        try:
            response = await self._client.post(
                self._url("/chat/completions"),
                json=payload,
                headers=self._headers(),
                timeout=self._settings.openai_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc
        raise_for_status(response, self.name)
        data = json_object(response, self.name)
        data["model"] = public_model
        data["id"] = f"chatcmpl-{request_id}"
        prompt, completion = _usage(data)
        return ChatResult(
            payload=data,
            provider=self.name,
            upstream_model=upstream_model,
            prompt_tokens=prompt,
            completion_tokens=completion,
        )

    async def stream(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
        request_id: str,
    ) -> AsyncIterator[StreamChunk]:
        """Stream SSE from OpenAI, re-stamping each JSON event.

        Args:
            body: Client body.
            upstream_model: Upstream model.
            public_model: Response model.
            request_id: Chunk id suffix.

        Returns:
            StreamChunk per data event. data None is [DONE].

        Raises:
            RetryableProviderError: Timeout, transport error, or 5xx before chunks flow.
            NonRetryableProviderError: Other 4xx before chunks flow.
        """
        payload = _forward_body(body, upstream_model, stream=True)
        # Without this, many OpenAI streams omit usage and we fall back to len/4.
        payload["stream_options"] = {"include_usage": True}
        try:
            async with self._client.stream(
                "POST",
                self._url("/chat/completions"),
                json=payload,
                headers=self._headers(),
                timeout=self._settings.openai_timeout_seconds,
            ) as response:
                if response.status_code >= 400:
                    raw = await response.aread()
                    replay = httpx.Response(response.status_code, content=raw)
                    raise_for_status(replay, self.name)
                async for data in iter_sse_data(response):
                    if data.strip() == "[DONE]":
                        yield StreamChunk(data=None)
                        return
                    try:
                        event: Any = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise map_transport(exc, self.name) from exc
                    if not isinstance(event, dict):
                        continue
                    event["model"] = public_model
                    event["id"] = f"chatcmpl-{request_id}"
                    text, prompt, completion = _chunk_bits(event)
                    yield StreamChunk(
                        data=event,
                        text_delta=text,
                        prompt_tokens=prompt,
                        completion_tokens=completion,
                    )
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc

    async def embeddings(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
    ) -> EmbeddingResult:
        """POST /embeddings and rewrite the model field.

        Args:
            body: Client body.
            upstream_model: Upstream model.
            public_model: Response model.

        Returns:
            EmbeddingResult.

        Raises:
            RetryableProviderError or NonRetryableProviderError.
        """
        payload = {key: value for key, value in body.items() if value is not None}
        payload["model"] = upstream_model
        try:
            response = await self._client.post(
                self._url("/embeddings"),
                json=payload,
                headers=self._headers(),
                timeout=self._settings.openai_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc
        raise_for_status(response, self.name)
        data = json_object(response, self.name)
        data["model"] = public_model
        prompt, _ = _usage(data)
        return EmbeddingResult(payload=data, provider=self.name, prompt_tokens=prompt)


def _forward_body(body: dict[str, Any], upstream_model: str, *, stream: bool) -> dict[str, Any]:
    payload = {key: value for key, value in body.items() if value is not None}
    payload["model"] = upstream_model
    payload["stream"] = stream
    return payload


def _usage(data: dict[str, Any]) -> tuple[int, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    prompt_tokens = int(prompt) if isinstance(prompt, int) else 0
    completion_tokens = int(completion) if isinstance(completion, int) else 0
    if prompt_tokens == 0 and completion_tokens == 0:
        text = _message_text(data)
        if text:
            completion_tokens = estimate_tokens(text)
    return prompt_tokens, completion_tokens


def _message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def _chunk_bits(event: dict[str, Any]) -> tuple[str, int | None, int | None]:
    text = ""
    choices = event.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            text = delta["content"]
    usage = event.get("usage")
    if not isinstance(usage, dict):
        return text, None, None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    prompt_tokens = int(prompt) if isinstance(prompt, int) else None
    completion_tokens = int(completion) if isinstance(completion, int) else None
    return text, prompt_tokens, completion_tokens
