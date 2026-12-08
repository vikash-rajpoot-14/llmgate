"""Normalized provider results."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from llmgate.errors import NonRetryableProviderError


@dataclass
class ChatResult:
    payload: dict[str, Any]
    provider: str
    upstream_model: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class StreamChunk:
    """One OpenAI SSE event. ``data is None`` means the terminal ``[DONE]``."""

    data: dict[str, Any] | None
    text_delta: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    provider: str = ""


@dataclass
class EmbeddingResult:
    payload: dict[str, Any]
    provider: str
    prompt_tokens: int


class BaseProvider(ABC):
    name: str
    configured: bool

    def __init__(self, name: str, configured: bool) -> None:
        self.name = name
        self.configured = configured

    @abstractmethod
    async def complete(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
        request_id: str,
    ) -> ChatResult:
        raise NotImplementedError

    async def stream(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
        request_id: str,
    ) -> AsyncIterator[StreamChunk]:
        result = await self.complete(
            body,
            upstream_model=upstream_model,
            public_model=public_model,
            request_id=request_id,
        )
        content = ""
        choices = result.payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                content = message["content"]
        yield StreamChunk(
            data={
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion.chunk",
                "created": result.payload.get("created", 0),
                "model": public_model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
            },
            text_delta=content,
        )
        yield StreamChunk(
            data={
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion.chunk",
                "created": result.payload.get("created", 0),
                "model": public_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": result.payload.get("usage"),
            },
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
        yield StreamChunk(data=None)

    async def embeddings(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
    ) -> EmbeddingResult:
        raise NonRetryableProviderError(
            f"embeddings are not supported by {self.name}",
            provider=self.name,
            status_code=400,
            code="not_supported",
        )
