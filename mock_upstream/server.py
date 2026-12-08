"""Fake OpenAI-compatible upstream with a configurable sleep.

Used by docker compose and the load test so the gateway can be exercised
without provider API keys. Responses are deterministic for a given prompt.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="LLMGate mock upstream")


def _latency() -> float:
    base = float(os.environ.get("MOCK_LATENCY_MS", "30")) / 1000
    jitter = float(os.environ.get("MOCK_JITTER_MS", "0")) / 1000
    if jitter <= 0:
        return base
    digest = hashlib.sha256(str(time.time_ns()).encode()).digest()
    fraction = int.from_bytes(digest[:2], "little") / 65535
    return base + (fraction * jitter)


def _last_user(body: dict[str, Any]) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
    return ""


def _tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": "mock-chat", "object": "model", "owned_by": "mock"}],
    }


@app.post("/v1/chat/completions")
async def chat(request: Request) -> Response:
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse({"error": {"message": "invalid body"}}, status_code=400)
    await asyncio.sleep(_latency())
    if str(body.get("model", "")).endswith("-fail"):
        return JSONResponse({"error": {"message": "mock upstream failure"}}, status_code=500)
    prompt = _last_user(body)
    content = f"mock:{prompt}"
    model = str(body.get("model") or "mock-chat")
    prompt_tokens = _tokens(prompt)
    completion_tokens = _tokens(content)
    created = int(time.time())
    if body.get("stream"):
        return StreamingResponse(
            _stream(model, content, prompt_tokens, completion_tokens, created),
            media_type="text/event-stream",
        )
    return JSONResponse(
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


async def _stream(
    model: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    created: int,
) -> AsyncIterator[bytes]:
    chunks: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    ]
    for chunk in chunks:
        yield f"data: {json.dumps(chunk)}\n\n".encode()
    yield b"data: [DONE]\n\n"


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> JSONResponse:
    body = await request.json()
    await asyncio.sleep(_latency())
    raw = body.get("input") if isinstance(body, dict) else ""
    texts = raw if isinstance(raw, list) else [str(raw)]
    data = []
    for index, text in enumerate(texts):
        data.append({"object": "embedding", "index": index, "embedding": _vector(str(text))})
    return JSONResponse(
        {
            "object": "list",
            "data": data,
            "model": body.get("model") if isinstance(body, dict) else "mock-embed",
            "usage": {"prompt_tokens": sum(_tokens(str(text)) for text in texts), "total_tokens": 1},
        }
    )


def _vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [((digest[index] / 127.5) - 1) for index in range(8)]


# Imported by the type checker as a response alias without pulling it into signatures above.
Response = JSONResponse | StreamingResponse
