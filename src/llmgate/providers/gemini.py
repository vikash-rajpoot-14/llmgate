"""Google Gemini generateContent, normalized to the OpenAI schema.

Each SSE event from ``streamGenerateContent?alt=sse`` carries only the new
text, not the full answer so far. That text becomes one OpenAI content delta.
``finishReason`` ``STOP`` maps to ``stop``, ``MAX_TOKENS`` to ``length``,
``SAFETY`` to ``content_filter``. Embeddings use ``batchEmbedContents`` and
are wrapped in the OpenAI list shape.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote

import httpx

from llmgate.config import Settings
from llmgate.errors import NonRetryableProviderError
from llmgate.normalize import estimate_tokens
from llmgate.providers.base import BaseProvider, ChatResult, EmbeddingResult, StreamChunk
from llmgate.providers.format import chat_chunk, chat_completion, embedding_payload, usage_dict
from llmgate.providers.http import json_object, map_transport, raise_for_status
from llmgate.providers.messages import merge_roles, split_system
from llmgate.providers.sse import iter_sse_data

_STOP = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter"}


class GeminiProvider(BaseProvider):
    """generateContent and batchEmbedContents adapter.

    System text becomes systemInstruction. user and assistant become user and model contents.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        super().__init__("gemini", configured=bool(settings.gemini_api_key))
        self._settings = settings
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._settings.gemini_api_key,
            "Content-Type": "application/json",
        }

    def _model_url(self, upstream_model: str, action: str) -> str:
        model = quote(upstream_model, safe="")
        base = self._settings.gemini_base_url.rstrip("/")
        return f"{base}/v1beta/models/{model}:{action}"

    def _payload(self, body: dict[str, Any]) -> dict[str, Any]:
        system, dialog = split_system(body.get("messages"))
        messages = merge_roles(dialog, first_role="user")
        contents = [
            {
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            }
            for message in messages
        ]
        payload: dict[str, Any] = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        config: dict[str, Any] = {}
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        if max_tokens is not None:
            config["maxOutputTokens"] = int(max_tokens)
        if body.get("temperature") is not None:
            config["temperature"] = body["temperature"]
        if body.get("top_p") is not None:
            config["topP"] = body["top_p"]
        if body.get("stop") is not None:
            stop = body["stop"]
            config["stopSequences"] = stop if isinstance(stop, list) else [stop]
        if config:
            payload["generationConfig"] = config
        return payload

    async def complete(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
        request_id: str,
    ) -> ChatResult:
        """POST :generateContent and map candidates[0] to a chat completion.

        Args:
            body: OpenAI-shaped body.
            upstream_model: Gemini model id, not URL-encoded by the caller.
            public_model: Response model.
            request_id: chatcmpl id suffix.

        Returns:
            ChatResult. Token counts prefer usageMetadata.

        Raises:
            RetryableProviderError or NonRetryableProviderError.
        """
        try:
            response = await self._client.post(
                self._model_url(upstream_model, "generateContent"),
                json=self._payload(body),
                headers=self._headers(),
                timeout=self._settings.gemini_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc
        raise_for_status(response, self.name)
        data = json_object(response, self.name)
        text, finish = _candidate(data)
        prompt, completion = _usage(data, text)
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
        """POST streamGenerateContent with alt=sse. Each event's text is one new delta, not the full answer.

        Args:
            body: OpenAI-shaped body.
            upstream_model: Gemini model id.
            public_model: Response model.
            request_id: Chunk id suffix.

        Returns:
            StreamChunk iterator. The last content chunk carries finish_reason and usage.

        Raises:
            Provider errors before the first yield when the status is bad.
        """
        url = self._model_url(upstream_model, "streamGenerateContent") + "?alt=sse"
        try:
            async with self._client.stream(
                "POST",
                url,
                json=self._payload(body),
                headers=self._headers(),
                timeout=self._settings.gemini_timeout_seconds,
            ) as response:
                if response.status_code >= 400:
                    raw = await response.aread()
                    raise_for_status(httpx.Response(response.status_code, content=raw), self.name)
                started = False
                prompt_tokens: int | None = None
                completion_tokens: int | None = None
                finish = "stop"
                async for data in iter_sse_data(response):
                    try:
                        event: Any = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    # Each SSE event carries the new text, not the full answer.
                    delta, event_finish = _candidate(event)
                    if event.get("candidates"):
                        finish = event_finish
                    prompt, completion = _usage(event, "")
                    if prompt:
                        prompt_tokens = prompt
                    if completion:
                        completion_tokens = completion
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
                    if delta:
                        yield StreamChunk(
                            data=chat_chunk(
                                request_id=request_id,
                                model=public_model,
                                delta={"content": delta},
                                finish_reason=None,
                            ),
                            text_delta=delta,
                        )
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

    async def embeddings(
        self,
        body: dict[str, Any],
        *,
        upstream_model: str,
        public_model: str,
    ) -> EmbeddingResult:
        """POST batchEmbedContents. Token-id inputs are rejected because Gemini wants text.

        Args:
            body: Embeddings body.
            upstream_model: Gemini embedding model.
            public_model: Response model.

        Returns:
            EmbeddingResult in the OpenAI list shape.

        Raises:
            NonRetryableProviderError when input is not strings. RetryableProviderError on 5xx and timeouts.
        """
        raw_input = body.get("input")
        texts = _string_inputs(raw_input)
        if texts is None:
            raise NonRetryableProviderError(
                "Gemini embeddings accept text input only",
                provider=self.name,
                status_code=400,
            )
        requests = [
            {
                "model": f"models/{upstream_model}",
                "content": {"parts": [{"text": text}]},
            }
            for text in texts
        ]
        try:
            response = await self._client.post(
                self._model_url(upstream_model, "batchEmbedContents"),
                json={"requests": requests},
                headers=self._headers(),
                timeout=self._settings.gemini_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise map_transport(exc, self.name) from exc
        raise_for_status(response, self.name)
        data = json_object(response, self.name)
        vectors = _vectors(data)
        prompt = estimate_tokens("\n".join(texts))
        return EmbeddingResult(
            payload=embedding_payload(model=public_model, vectors=vectors, prompt_tokens=prompt),
            provider=self.name,
            prompt_tokens=prompt,
        )


def _candidate(data: dict[str, Any]) -> tuple[str, str]:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        return "", "stop"
    candidate = candidates[0]
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    finish = _STOP.get(str(candidate.get("finishReason") or ""), "stop")
    return "".join(texts), finish


def _usage(data: dict[str, Any], text: str) -> tuple[int, int]:
    usage = data.get("usageMetadata")
    if isinstance(usage, dict):
        prompt = _int(usage.get("promptTokenCount"))
        completion = _int(usage.get("candidatesTokenCount"))
        if prompt or completion:
            return prompt, completion
    if text:
        return 0, estimate_tokens(text)
    return 0, 0


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return int(value)


def _string_inputs(value: Any) -> list[str] | None:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [str(item) for item in value]
    return None


def _vectors(data: dict[str, Any]) -> list[list[float]]:
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list):
        return []
    vectors: list[list[float]] = []
    for item in embeddings:
        values = item.get("values") if isinstance(item, dict) else None
        if isinstance(values, list):
            vectors.append([float(number) for number in values if isinstance(number, int | float)])
    return vectors
