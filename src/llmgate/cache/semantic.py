"""Redis vector search over prompt embeddings."""

from __future__ import annotations

import struct
import uuid
from typing import Any, Protocol

from llmgate.cache.embedder import Embedder
from llmgate.cache.entry import CacheEntry, load_entry
from llmgate.logging import get_logger

logger = get_logger()

_TAG_SPECIALS = set(r",.<>{}[]\"':;!@#$%^&*()-+=~|")


class VectorRedis(Protocol):
    async def hset(self, name: str, mapping: dict[str, str | bytes]) -> object: ...

    async def expire(self, name: str, time: int) -> object: ...

    async def execute_command(self, *args: str | bytes | int) -> object: ...

    async def aclose(self) -> None: ...


class SemanticCache:
    def __init__(
        self,
        redis: VectorRedis,
        embedder: Embedder,
        *,
        prefix: str,
        ttl_seconds: int,
        threshold: float,
        dim: int,
        enabled: bool,
    ) -> None:
        self.redis = redis
        self.embedder = embedder
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self.threshold = threshold
        self.dim = dim
        self.enabled = enabled
        self.available = False
        self.index_name = f"{prefix}:sem:idx"

    async def setup(self) -> None:
        if not self.enabled:
            self.available = False
            return
        try:
            await self.redis.execute_command(*self.create_command())
        except Exception as exc:
            message = str(exc).lower()
            if "already exists" in message:
                self.available = True
                return
            logger.warning("semantic cache unavailable", error=str(exc))
            self.available = False
            return
        self.available = True

    def create_command(self) -> tuple[str | int, ...]:
        return (
            "FT.CREATE",
            self.index_name,
            "ON",
            "HASH",
            "PREFIX",
            "1",
            f"{self.prefix}:sem:",
            "SCHEMA",
            "model",
            "TAG",
            "embedding",
            "VECTOR",
            "HNSW",
            "6",
            "TYPE",
            "FLOAT32",
            "DIM",
            str(self.dim),
            "DISTANCE_METRIC",
            "COSINE",
            "payload",
            "TEXT",
        )

    async def get(self, model: str, text: str) -> CacheEntry | None:
        if not self.available or not text.strip():
            return None
        try:
            vector = await self.embedder.embed(text)
            if len(vector) != self.dim:
                return None
            raw = await self.redis.execute_command(*self.search_command(model, vector))
        except Exception:
            logger.warning("semantic cache read failed")
            return None
        found = parse_search(raw)
        if found is None:
            return None
        distance, payload = found
        # Redis COSINE distance is 1 - cosine similarity.
        if distance > (1.0 - self.threshold):
            return None
        return load_entry(payload)

    async def set(self, model: str, text: str, entry: CacheEntry) -> None:
        if not self.available or not text.strip():
            return
        try:
            vector = await self.embedder.embed(text)
            if len(vector) != self.dim:
                return None
            key = f"{self.prefix}:sem:{uuid.uuid4().hex}"
            await self.redis.hset(
                key,
                mapping={
                    "model": model,
                    "payload": entry.dump(),
                    "embedding": pack_vector(vector),
                },
            )
            await self.redis.expire(key, self.ttl_seconds)
        except Exception:
            logger.warning("semantic cache write failed")
        return None

    def search_command(self, model: str, vector: list[float]) -> tuple[str | bytes | int, ...]:
        query = f"@model:{{{escape_tag(model)}}}=>[KNN 1 @embedding $vec AS dist]"
        return (
            "FT.SEARCH",
            self.index_name,
            query,
            "PARAMS",
            "2",
            "vec",
            pack_vector(vector),
            "SORTBY",
            "dist",
            "ASC",
            "LIMIT",
            "0",
            "1",
            "DIALECT",
            "2",
        )


def pack_vector(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def escape_tag(value: str) -> str:
    return "".join(f"\\{char}" if char in _TAG_SPECIALS else char for char in value)


def parse_search(raw: object) -> tuple[float, str] | None:
    """Pull ``(distance, payload)`` out of an FT.SEARCH reply.

    Redis Stack with RESP3 returns a dict. Older clients return the flat
    ``[count, key, fields]`` array. Both are accepted.
    """
    if isinstance(raw, dict):
        return _parse_resp3(raw)
    if not isinstance(raw, list | tuple) or len(raw) < 3:
        return None
    fields = raw[2]
    if not isinstance(fields, list | tuple):
        return None
    parsed: dict[str, str] = {}
    items = list(fields)
    for index in range(0, len(items) - 1, 2):
        key = _text(items[index])
        value = _text(items[index + 1])
        if key is not None and value is not None:
            parsed[key] = value
    return _pair(parsed.get("payload"), parsed.get("dist"))


def _parse_resp3(raw: dict[Any, Any]) -> tuple[float, str] | None:
    results = raw.get(b"results", raw.get("results"))
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        return None
    attributes = results[0].get(b"extra_attributes", results[0].get("extra_attributes"))
    if not isinstance(attributes, dict):
        return None
    payload = attributes.get(b"payload", attributes.get("payload"))
    distance = attributes.get(b"dist", attributes.get("dist"))
    return _pair(_text(payload), _text(distance))


def _pair(payload: str | None, distance_raw: str | None) -> tuple[float, str] | None:
    if payload is None or distance_raw is None:
        return None
    try:
        distance = float(distance_raw)
    except ValueError:
        return None
    return distance, payload


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    if isinstance(value, int | float):
        return str(value)
    return None
