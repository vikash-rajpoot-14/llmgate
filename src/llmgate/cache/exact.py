"""Exact response cache.

``GatewayService`` calls this before the semantic cache. The key is
``{prefix}:exact:{sha256}`` where the hash comes from ``normalize.fingerprint``.
Two requests share an entry only when model, messages, and sampling params match.
``stream`` is not part of the hash, so a streaming client can replay a stored JSON body.
"""

from __future__ import annotations

from typing import Protocol

from llmgate.cache.entry import CacheEntry, load_entry
from llmgate.logging import get_logger

logger = get_logger()


class TextRedis(Protocol):
    """The Redis commands the exact cache and the token bucket need.

    Production uses redis.asyncio with decode_responses=True. Tests use FakeRedis.
    """

    async def get(self, key: str) -> str | bytes | None:
        """Read one string key.

        Args:
            key: Full Redis key.

        Returns:
            The value, or None.

        Raises:
            Nothing.
        """
        ...

    async def set(self, key: str, value: str, ex: int | None = None) -> object:
        """Write one string key.

        Args:
            key: Full Redis key.
            value: JSON payload.
            ex: TTL seconds, or None.

        Returns:
            Whatever the client returns. Callers ignore it.

        Raises:
            Nothing.
        """
        ...

    async def ping(self) -> object:
        """Liveness used by /readyz.

        Returns:
            Truthy when Redis answered.

        Raises:
            Nothing.
        """
        ...

    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> object:
        """Run the token-bucket Lua script.

        Args:
            script: TOKEN_BUCKET_LUA.
            numkeys: Always 1.
            keys_and_args: Key then ARGV.

        Returns:
            The Lua array [allowed, tokens, retry_after_ms].

        Raises:
            Nothing.
        """
        ...

    async def aclose(self) -> None:
        """Close the client. Tests and lifespan both call this.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        ...


class ExactCache:
    """GET/SET of a JSON ``CacheEntry``. Redis errors fail open (treat as a miss)."""

    def __init__(self, redis: TextRedis, *, prefix: str, ttl_seconds: int, enabled: bool) -> None:
        self.redis = redis
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled

    def _key(self, fingerprint: str) -> str:
        # fingerprint is already a sha256 hex digest of the normalized request.
        return f"{self.prefix}:exact:{fingerprint}"

    async def get(self, fingerprint: str) -> CacheEntry | None:
        """Look up a fingerprint. Redis errors are logged and treated as a miss.

        Args:
            fingerprint: sha256 hex from normalize.fingerprint.

        Returns:
            CacheEntry or None.

        Raises:
            Nothing.
        """
        if not self.enabled:
            return None
        try:
            raw = await self.redis.get(self._key(fingerprint))
        except Exception:
            logger.warning("exact cache read failed")
            return None
        return load_entry(raw)

    async def set(self, fingerprint: str, entry: CacheEntry) -> None:
        """Store an entry with the configured TTL. Write errors are logged and ignored.

        Args:
            fingerprint: sha256 hex.
            entry: Response to replay later.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        if not self.enabled:
            return
        try:
            await self.redis.set(self._key(fingerprint), entry.dump(), ex=self.ttl_seconds)
        except Exception:
            logger.warning("exact cache write failed")
