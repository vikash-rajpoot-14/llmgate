"""What a cache hit returns to the gateway."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    provider: str
    payload: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int

    def dump(self) -> str:
        return json.dumps(
            {
                "provider": self.provider,
                "payload": self.payload,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            },
            separators=(",", ":"),
        )


def load_entry(raw: str | bytes | None) -> CacheEntry | None:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    payload = data.get("payload")
    if not isinstance(payload, dict):
        return None
    provider = data.get("provider")
    return CacheEntry(
        provider=provider if isinstance(provider, str) else "unknown",
        payload=payload,
        prompt_tokens=_int(data.get("prompt_tokens")),
        completion_tokens=_int(data.get("completion_tokens")),
    )


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return int(value)
