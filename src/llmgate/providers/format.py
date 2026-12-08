"""Build OpenAI chat objects from normalized text.

Anthropic and Gemini adapters call these so the gateway can treat every
provider as if it returned OpenAI JSON. The OpenAI adapter does not need
them for the happy path because the upstream is already in that shape.
"""

from __future__ import annotations

import json
import time
from typing import Any


def chat_completion(
    *,
    request_id: str,
    model: str,
    content: str | None,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, Any]:
    """Build an OpenAI chat.completion object from plain text.

    Args:
        request_id: Id suffix.
        model: Public model name.
        content: Assistant text.
        finish_reason: stop, length, or content_filter.
        prompt_tokens: Input count.
        completion_tokens: Output count.

    Returns:
        JSON-ready dict.

    Raises:
        Nothing.
    """
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def chat_chunk(
    *,
    request_id: str,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one OpenAI chat.completion.chunk.

    Args:
        request_id: Id suffix, stable across chunks of one response.
        model: Public model.
        delta: Role or content fragment.
        finish_reason: None until the last content-bearing chunk.
        usage: Set on the final chunk when the provider reported tokens.

    Returns:
        JSON-ready dict.

    Raises:
        Nothing.
    """
    body: dict[str, Any] = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def dump_sse(data: dict[str, Any] | None) -> bytes:
    """Encode one SSE event.

    Args:
        data: Chunk dict, or None for the terminal [DONE].

    Returns:
        bytes ending in a blank line.

    Raises:
        Nothing.
    """
    if data is None:
        return b"data: [DONE]\n\n"
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def usage_dict(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    """OpenAI usage object.

    Args:
        prompt_tokens: Input.
        completion_tokens: Output.

    Returns:
        Dict with prompt, completion, and total.

    Raises:
        Nothing.
    """
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def embedding_payload(
    *,
    model: str,
    vectors: list[list[float]],
    prompt_tokens: int,
) -> dict[str, Any]:
    """Wrap vectors in the OpenAI embeddings list.

    Args:
        model: Public model.
        vectors: One vector per input.
        prompt_tokens: Billable input tokens.

    Returns:
        JSON-ready dict.

    Raises:
        Nothing.
    """
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(vectors)],
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }
