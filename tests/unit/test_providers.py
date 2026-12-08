from __future__ import annotations

import json

import httpx
import pytest
import respx
from tests.conftest import make_settings

from llmgate.providers.anthropic import AnthropicProvider
from llmgate.providers.gemini import GeminiProvider
from llmgate.providers.openai import OpenAIProvider


@pytest.mark.asyncio
async def test_openai_complete_and_stream() -> None:
    settings = make_settings()
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
    upstream = {
        "id": "up",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }
    chunks = [
        {
            "id": "up",
            "object": "chat.completion.chunk",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "he"}, "finish_reason": None}],
        },
        {
            "id": "up",
            "object": "chat.completion.chunk",
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        },
    ]
    raw = b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks) + b"data: [DONE]\n\n"
    async with httpx.AsyncClient() as client:
        provider = OpenAIProvider(settings, client)
        with respx.mock:
            route = respx.post("https://openai.test/v1/chat/completions")
            route.side_effect = [
                httpx.Response(200, json=upstream),
                httpx.Response(200, content=raw),
            ]
            result = await provider.complete(
                body,
                upstream_model="gpt-4o-mini",
                public_model="public",
                request_id="abc",
            )
            assert result.payload["model"] == "public"
            assert result.prompt_tokens == 2
            pieces = []
            async for chunk in provider.stream(
                body,
                upstream_model="gpt-4o-mini",
                public_model="public",
                request_id="abc",
            ):
                if chunk.text_delta:
                    pieces.append(chunk.text_delta)
                if chunk.prompt_tokens:
                    assert chunk.prompt_tokens == 2
            assert pieces == ["he"]


@pytest.mark.asyncio
async def test_openai_retries_status_and_embeddings() -> None:
    settings = make_settings()
    async with httpx.AsyncClient() as client:
        provider = OpenAIProvider(settings, client)
        with respx.mock:
            respx.post("https://openai.test/v1/chat/completions").mock(
                return_value=httpx.Response(503, json={"error": {"message": "busy"}})
            )
            with pytest.raises(Exception, match="busy"):
                await provider.complete(
                    {"model": "m", "messages": []},
                    upstream_model="m",
                    public_model="m",
                    request_id="1",
                )
            respx.post("https://openai.test/v1/embeddings").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "data": [{"embedding": [0.1, 0.2], "index": 0, "object": "embedding"}],
                        "model": "text-embedding-3-small",
                        "usage": {"prompt_tokens": 3, "total_tokens": 3},
                    },
                )
            )
            embedded = await provider.embeddings(
                {"model": "text-embedding-3-small", "input": "hi"},
                upstream_model="text-embedding-3-small",
                public_model="text-embedding-3-small",
            )
            assert embedded.prompt_tokens == 3
            assert embedded.payload["data"][0]["embedding"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_anthropic_and_gemini_are_normalized() -> None:
    settings = make_settings()
    messages = {
        "model": "demo",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
        "max_tokens": 16,
    }
    async with httpx.AsyncClient() as client:
        anthropic = AnthropicProvider(settings, client)
        gemini = GeminiProvider(settings, client)
        with respx.mock:
            respx.post("https://anthropic.test/v1/messages").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "id": "msg_1",
                        "content": [{"type": "text", "text": "hello"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 4, "output_tokens": 2},
                    },
                )
            )
            result = await anthropic.complete(messages, upstream_model="claude", public_model="claude", request_id="r1")
            assert result.payload["choices"][0]["message"]["content"] == "hello"
            assert result.payload["choices"][0]["finish_reason"] == "stop"
            assert result.prompt_tokens == 4

            stream = (
                "event: message_start\n"
                'data: {"type":"message_start","message":{"usage":{"input_tokens":4}}}\n\n'
                "event: content_block_delta\n"
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"yo"}}\n\n'
                "event: message_delta\n"
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
            )
            respx.post("https://anthropic.test/v1/messages").mock(
                return_value=httpx.Response(200, content=stream.encode())
            )
            texts = []
            async for chunk in anthropic.stream(
                messages, upstream_model="claude", public_model="claude", request_id="r1"
            ):
                if chunk.text_delta:
                    texts.append(chunk.text_delta)
            assert texts == ["yo"]

            respx.post("https://gemini.test/v1beta/models/gemini-2.0-flash:generateContent").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "gemini"}], "role": "model"},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1},
                    },
                )
            )
            gem = await gemini.complete(
                messages,
                upstream_model="gemini-2.0-flash",
                public_model="gemini-2.0-flash",
                request_id="g1",
            )
            assert gem.payload["choices"][0]["message"]["content"] == "gemini"

            gemini_stream = (
                'data: {"candidates":[{"content":{"parts":[{"text":"gem"}],"role":"model"},"finishReason":"STOP"}],'
                '"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1}}\n\n'
            )
            respx.post(url__regex=r"https://gemini.test/v1beta/models/.*:streamGenerateContent.*").mock(
                return_value=httpx.Response(200, content=gemini_stream.encode())
            )
            parts = []
            async for chunk in gemini.stream(
                messages,
                upstream_model="gemini-2.0-flash",
                public_model="gemini-2.0-flash",
                request_id="g1",
            ):
                if chunk.text_delta:
                    parts.append(chunk.text_delta)
            assert parts == ["gem"]

            respx.post("https://gemini.test/v1beta/models/text-embedding-004:batchEmbedContents").mock(
                return_value=httpx.Response(200, json={"embeddings": [{"values": [0.5, 0.25]}]})
            )
            embedded = await gemini.embeddings(
                {"model": "text-embedding-004", "input": ["alpha"]},
                upstream_model="text-embedding-004",
                public_model="text-embedding-004",
            )
            assert embedded.payload["data"][0]["embedding"] == [0.5, 0.25]
