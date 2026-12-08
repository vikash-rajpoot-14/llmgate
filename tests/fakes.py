"""In-memory stand-ins for Redis so unit tests do not need Docker."""

from __future__ import annotations

import math
import struct
from typing import Any


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.buckets: dict[str, tuple[float, float]] = {}
        self.fail_get = False

    async def get(self, key: str) -> str | None:
        if self.fail_get:
            raise RuntimeError("redis down")
        return self.values.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.values[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    async def eval(self, script: str, numkeys: int, *args: str) -> list[float]:
        del script, numkeys
        key = args[0]
        capacity = float(args[1])
        refill = float(args[2])
        cost = float(args[3])
        now = float(args[4])
        force = args[6] == "1"
        tokens, ts = self.buckets.get(key, (capacity, now))
        elapsed = max(0.0, now - ts)
        tokens = min(capacity, tokens + elapsed * refill)
        retry = 0.0
        if force or tokens >= cost:
            tokens = max(0.0, tokens - cost) if force else tokens - cost
            allowed = 1.0
        else:
            allowed = 0.0
            retry = math.ceil((cost - tokens) / refill) if refill else 1000.0
        self.buckets[key] = (tokens, now)
        return [allowed, tokens, retry]


class FakeVectorRedis:
    """Enough of RediSearch for the semantic cache: create, hash set, KNN scan."""

    def __init__(self) -> None:
        self.created = False
        self.hashes: dict[str, dict[str, str | bytes]] = {}
        self.fail = False

    async def hset(self, name: str, mapping: dict[str, str | bytes]) -> int:
        self.hashes[name] = dict(mapping)
        return 1

    async def expire(self, name: str, time: int) -> bool:
        del name, time
        return True

    async def execute_command(self, *args: str | bytes | int) -> Any:
        if self.fail:
            raise RuntimeError("vector index down")
        command = str(args[0])
        if command == "FT.CREATE":
            if self.created:
                raise RuntimeError("Index already exists")
            self.created = True
            return b"OK"
        if command == "FT.SEARCH":
            return self._search(args)
        raise AssertionError(command)

    async def aclose(self) -> None:
        return None

    def _search(self, args: tuple[str | bytes | int, ...]) -> list[Any]:
        blob = next(arg for arg in args if isinstance(arg, bytes))
        query = struct.unpack(f"<{len(blob) // 4}f", blob)
        best_key = ""
        best_distance = 2.0
        best_payload = ""
        for key, mapping in self.hashes.items():
            raw = mapping.get("embedding")
            payload = mapping.get("payload")
            if not isinstance(raw, bytes) or not isinstance(payload, str):
                continue
            stored = struct.unpack(f"<{len(raw) // 4}f", raw)
            distance = 1.0 - _dot(query, stored)
            if distance < best_distance:
                best_distance = distance
                best_key = key
                best_payload = payload
        if not best_key:
            return [0]
        return [1, best_key.encode(), [b"payload", best_payload.encode(), b"dist", str(best_distance).encode()]]


def _dot(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))
