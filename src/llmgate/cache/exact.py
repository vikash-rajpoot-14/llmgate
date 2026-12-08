"""Hash-keyed response cache."""

from __future__ import annotations

from typing import Protocol

from llmgate.cache.entry import CacheEntry, load_entry
from llmgate.logging import get_logger

logger = get_logger()


class TextRedis(Protocol):
    async def get(self, key: str) -> str | bytes | None: ...

    async def set(self, key: str, value: str, ex: int | None = None) -> object: ...

    async def ping(self) -> object: ...

    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> object: ...

    async def aclose(self) -> None: ...


class ExactCache:
    def __init__(self, redis: TextRedis, *, prefix: str, ttl_seconds: int, enabled: bool) -> None:
        self.redis = redis
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled

    def _key(self, fingerprint: str) -> str:
        return f"{self.prefix}:exact:{fingerprint}"

    async def get(self, fingerprint: str) -> CacheEntry | None:
        if not self.enabled:
            return None
        try:
            raw = await self.redis.get(self._key(fingerprint))
        except Exception:
            logger.warning("exact cache read failed")
            return None
        return load_entry(raw)

    async def set(self, fingerprint: str, entry: CacheEntry) -> None:
        if not self.enabled:
            return
        try:
            await self.redis.set(self._key(fingerprint), entry.dump(), ex=self.ttl_seconds)
        except Exception:
            logger.warning("exact cache write failed")
