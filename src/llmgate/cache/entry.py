"""What a cache hit returns to the gateway.

Both caches store this envelope: the OpenAI JSON, the provider name, and
the token counts used for TPM and the ledger.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    """What both caches store: the OpenAI JSON body, who produced it, and token counts.

    The gateway replays payload on a hit and uses the token counts for TPM and the ledger.
    """

    provider: str
    payload: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int

    def dump(self) -> str:
        """Serialize this entry for Redis.

        Returns:
            Compact JSON.

        Raises:
            Nothing.
        """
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
    """Parse a cache value. Corrupt payloads are misses, not errors.

    Args:
        raw: Redis string or bytes, or None.

    Returns:
        CacheEntry or None.

    Raises:
        Nothing.
    """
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
