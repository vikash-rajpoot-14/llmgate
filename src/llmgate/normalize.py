"""Request normalization shared by caching, guardrails, and token estimates.

``fingerprint`` is the exact-cache key. ``messages_text`` feeds injection
and the semantic embedder. ``estimate_tokens`` is the TPM pre-charge when
the provider has not reported usage yet.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def content_to_text(content: Any) -> str:
    """Flatten a message content field into text for hashing, PII, and injection.

    Args:
        content: A string, a list of text parts, or None.

    Returns:
        Joined text. Image parts are skipped.

    Raises:
        Nothing.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def messages_text(messages: Any) -> str:
    """Join messages as 'role: text' lines.

    Args:
        messages: The raw messages array, or anything else (treated as empty).

    Returns:
        One block of text for the injection classifier and the semantic embedder.

    Raises:
        Nothing.
    """
    if not isinstance(messages, list):
        return ""
    chunks: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "")
        chunks.append(f"{role}: {content_to_text(message.get('content'))}")
    return "\n".join(chunks)


def estimate_tokens(text: str) -> int:
    """Rough stand-in when a provider omits usage. About four characters per token."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def embedding_input_text(value: Any) -> str:
    """Turn an embeddings input into one string for redaction and token estimates.

    Args:
        value: A string, a list of strings, or token-id lists.

    Returns:
        Newline-joined text.

    Raises:
        Nothing.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, list):
                parts.append(" ".join(str(piece) for piece in item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(value)


def fingerprint(body: dict[str, Any]) -> str:
    """Hash the parts of a request that should share a cache entry.

    ``stream`` is intentionally excluded so a streaming and non-streaming call
    with the same prompt can reuse one stored completion.
    """
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
    relevant = {
        "model": body.get("model"),
        "messages": body.get("messages"),
        "input": body.get("input"),
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "max_tokens": max_tokens,
        "stop": body.get("stop"),
        "seed": body.get("seed"),
        "tools": body.get("tools"),
        "tool_choice": body.get("tool_choice"),
        "response_format": body.get("response_format"),
        "n": body.get("n", 1),
        "dimensions": body.get("dimensions"),
    }
    raw = json.dumps(relevant, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cache_eligibility(body: dict[str, Any], header: str | None, *, enabled: bool) -> str:
    """Return ``off``, ``bypass``, ``skip``, or ``use``."""
    if not enabled:
        return "off"
    if header is not None and header.strip().lower() in {"bypass", "off", "no-store"}:
        return "bypass"
    count = body.get("n", 1)
    if count not in (None, 1):
        return "skip"
    temperature = body.get("temperature")
    seed = body.get("seed")
    if temperature is not None:
        try:
            warm = float(temperature) > 0
        except (TypeError, ValueError):
            warm = False
        if warm and seed is None:
            return "skip"
    return "use"
