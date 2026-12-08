"""Anthropic Messages API, normalized to the OpenAI chat schema.

Non-streaming: ``content[].text`` becomes ``choices[0].message.content``,
and ``stop_reason`` ``end_turn`` becomes ``stop``. Tool-use blocks are
JSON dumped into that same string. They are not OpenAI ``tool_calls``.

Streaming: Anthropic's event types are rewritten as OpenAI chunks.
``message_start`` emits the assistant role and captures input tokens.
``content_block_delta`` with ``text_delta`` emits a content chunk.
``message_delta`` emits the finish reason and output tokens.
The gateway then appends ``data: [DONE]``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llmgate.config import Settings
from llmgate.normalize import estimate_tokens
from llmgate.providers.base import BaseProvider, ChatResult, StreamChunk
from llmgate.providers.format import chat_chunk, chat_completion, usage_dict
from llmgate.providers.http import json_object, map_transport, raise_for_status
from llmgate.providers.messages import merge_roles, split_system
from llmgate.providers.sse import iter_sse_data

_STOP = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
}


class AnthropicProvider(BaseProvider):
    """Messages API adapter. max_tokens defaults to 1024 because Anthropic requires it."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        super().__init__("anthropic", configured=bool(settings.anthropic_api_key))
        self._settings = settings
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def _url(self) -> str:
        return self._settings.anthropic_base_url.rstrip("/") + "/v1/messages"

    def _payload(self, body: dict[str, Any], upstream_model: str, *, stream: bool) -> dict[str, Any]:
        system, dialog = split_system(body.get("messages"))
        messages = merge_roles(dialog, first_role="user")
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 1024
        payload: dict[str, Any] = {
            "model": upstream_model,
            "max_tokens": int(max_tokens),
            "messages": messages,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if body.get("temperature") is not None:
            payload["temperature"] = body["temperature"]
        if body.get("top_p") is not None:
            payload["top_p"] = body["top_p"]
        if body.get("stop") is not None:
            stop = body["stop"]
            payload["stop_sequences"] = stop if isinstance(stop, list) else [stop]
        return payload

    async def complete(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
        request_id: str,
    ) -> ChatResult:
        """POST /v1/messages and map the result to a chat completion.

        Args:
            body: OpenAI-shaped body. messages are converted.
            upstream_model: Anthropic model id.
            public_model: Name on the gateway response.
            request_id: chatcmpl id suffix.

        Returns:
            ChatResult.

        Raises:
            RetryableProviderError or NonRetryableProviderError.
        """
        try:
            response = await self._client.post(
                self._url(),
                json=self._payload(body, upstream_model, stream=False),
                headers=self._headers(),
                timeout=self._settings.anthropic_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc
        raise_for_status(response, self.name)
        data = json_object(response, self.name)
        text = _content_text(data.get("content"))
        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        prompt = _int(usage.get("input_tokens")) or estimate_tokens(text)
        completion = _int(usage.get("output_tokens")) or estimate_tokens(text)
        finish = _STOP.get(str(data.get("stop_reason") or ""), "stop")
        payload = chat_completion(
            request_id=request_id,
            model=public_model,
            content=text,
            finish_reason=finish,
            prompt_tokens=prompt,
            completion_tokens=completion,
        )
        return ChatResult(
            payload=payload,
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
        """Translate Anthropic SSE events into OpenAI chunks. See the module docstring for the event map.

        Args:
            body: OpenAI-shaped body.
            upstream_model: Anthropic model.
            public_model: Response model.
            request_id: Chunk id suffix.

        Returns:
            StreamChunk iterator ending with data None.

        Raises:
            Provider errors when the HTTP status is bad, before any chunk is yielded.
        """
        try:
            async with self._client.stream(
                "POST",
                self._url(),
                json=self._payload(body, upstream_model, stream=True),
                headers=self._headers(),
                timeout=self._settings.anthropic_timeout_seconds,
            ) as response:
                if response.status_code >= 400:
                    raw = await response.aread()
                    raise_for_status(httpx.Response(response.status_code, content=raw), self.name)
                started = False
                prompt_tokens: int | None = None
                completion_tokens: int | None = None
                async for data in iter_sse_data(response):
                    try:
                        event: Any = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("type")
                    # Anthropic event -> OpenAI chunk. Other event types are ignored.
                    if kind == "message_start":
                        message = event.get("message")
                        started_usage: dict[str, Any] = {}
                        if isinstance(message, dict):
                            raw_started = message.get("usage")
                            if isinstance(raw_started, dict):
                                started_usage = raw_started
                        if started_usage:
                            prompt_tokens = _int(started_usage.get("input_tokens")) or None
                        if not started:
                            started = True
                            yield StreamChunk(
                                data=chat_chunk(
                                    request_id=request_id,
                                    model=public_model,
                                    delta={"role": "assistant"},
                                    finish_reason=None,
                                )
                            )
                    elif kind == "content_block_delta":
                        block = event.get("delta")
                        text = ""
                        if isinstance(block, dict):
                            raw_text = block.get("text")
                            if isinstance(raw_text, str):
                                text = raw_text
                        if not text:
                            continue
                        if not started:
                            started = True
                            yield StreamChunk(
                                data=chat_chunk(
                                    request_id=request_id,
                                    model=public_model,
                                    delta={"role": "assistant"},
                                    finish_reason=None,
                                )
                            )
                        yield StreamChunk(
                            data=chat_chunk(
                                request_id=request_id,
                                model=public_model,
                                delta={"content": text},
                                finish_reason=None,
                            ),
                            text_delta=text,
                        )
                    elif kind == "message_delta":
                        raw_delta = event.get("delta")
                        raw_usage = event.get("usage")
                        finish_delta: dict[str, Any] = raw_delta if isinstance(raw_delta, dict) else {}
                        finish_usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
                        if _int(finish_usage.get("output_tokens")):
                            completion_tokens = _int(finish_usage.get("output_tokens"))
                        finish = _STOP.get(str(finish_delta.get("stop_reason") or ""), "stop")
                        yield StreamChunk(
                            data=chat_chunk(
                                request_id=request_id,
                                model=public_model,
                                delta={},
                                finish_reason=finish,
                                usage=usage_dict(prompt_tokens or 0, completion_tokens or 0),
                            ),
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )
                yield StreamChunk(data=None, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc


def _content_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif block.get("type") == "tool_use":
            parts.append(json.dumps({"tool": block.get("name"), "input": block.get("input")}))
    return "".join(parts)


def _int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return 0
