"""Redis token buckets for requests per minute and tokens per minute.

The Lua script is the production implementation. It refills continuously and
stores the remaining tokens on a hash that expires after two minutes of idle.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from llmgate.cache.exact import TextRedis
from llmgate.errors import GatewayUnavailable, RateLimitError

# Token bucket, one Redis hash per limit.
# tokens refill continuously: refill_per_ms = capacity / 60_000,
# so a 60 RPM key gains 0.001 token each millisecond (one full token per second).
# ARGV: capacity, refill_per_ms, cost, now_ms, ttl_ms, force (0/1).
# force=1 is the post-call completion charge: it may drain the bucket to zero
# but must not 429 a response we already paid the provider for.
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_ms = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local now_ms = tonumber(ARGV[4])
local ttl_ms = tonumber(ARGV[5])
local force = tonumber(ARGV[6])
local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil then
  tokens = capacity
  ts = now_ms
end
local elapsed = math.max(0, now_ms - ts)
tokens = math.min(capacity, tokens + (elapsed * refill_per_ms))
local allowed = 0
local retry_after_ms = 0
if force == 1 then
  tokens = math.max(0, tokens - cost)
  allowed = 1
elseif tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  if refill_per_ms > 0 then
    retry_after_ms = math.ceil((cost - tokens) / refill_per_ms)
  else
    retry_after_ms = ttl_ms
  end
end
redis.call('HSET', key, 'tokens', tokens, 'ts', now_ms)
redis.call('PEXPIRE', key, ttl_ms)
return {allowed, tokens, retry_after_ms}
"""


@dataclass(frozen=True)
class LimitDecision:
    """Result of one Lua token-bucket call.

    allowed is false when the bucket could not cover cost. retry_after_seconds is how long the caller should wait.
    """

    allowed: bool
    remaining: float
    retry_after_seconds: float


class RateLimiter:
    """Two buckets per key: ``:rl:rpm:`` costs 1, ``:rl:tpm:`` costs tokens.

    Redis down raises ``GatewayUnavailable`` (fail closed). A missing limit
    would otherwise let a flood through.
    """

    def __init__(self, redis: TextRedis, *, prefix: str, clock: Callable[[], float] | None = None) -> None:
        self.redis = redis
        self.prefix = prefix
        self.clock = clock or time.time

    async def consume(self, key_id: str, *, rpm_limit: int, tpm_limit: int, token_cost: int) -> None:
        """Take one request and ``token_cost`` tokens, or raise 429.

        Args:
            key_id: Virtual key id, not the secret.
            rpm_limit: Bucket capacity per minute for requests.
            tpm_limit: Bucket capacity per minute for tokens.
            token_cost: Prompt estimate (about 4 characters per token).

        Raises:
            RateLimitError: Not enough tokens. ``retry_after`` is seconds until
                the bucket would cover ``cost`` at the steady refill rate.
            GatewayUnavailable: Redis or the Lua reply is unusable.
        """
        rpm = await self._take(f"{self.prefix}:rl:rpm:{key_id}", rpm_limit, 1, force=False)
        if not rpm.allowed:
            raise RateLimitError(
                "Request rate limit exceeded",
                retry_after=max(rpm.retry_after_seconds, 0.1),
            )
        if token_cost <= 0:
            return
        tpm = await self._take(
            f"{self.prefix}:rl:tpm:{key_id}",
            tpm_limit,
            token_cost,
            force=False,
        )
        if not tpm.allowed:
            raise RateLimitError(
                "Token rate limit exceeded",
                retry_after=max(tpm.retry_after_seconds, 0.1),
            )

    async def charge_tokens(self, key_id: str, *, tpm_limit: int, token_cost: int) -> None:
        """Apply usage after the provider responds. Never fails the caller."""
        if token_cost <= 0:
            return
        await self._take(
            f"{self.prefix}:rl:tpm:{key_id}",
            tpm_limit,
            token_cost,
            force=True,
        )

    async def _take(self, key: str, capacity: int, cost: int, *, force: bool) -> LimitDecision:
        if capacity <= 0:
            raise RateLimitError("Rate limit is zero", retry_after=60)
        # Full bucket every 60s, spread evenly. 60_000 ms, not 60, because now_ms is milliseconds.
        refill_per_ms = capacity / 60_000
        now_ms = str(int(self.clock() * 1000))
        try:
            raw = await self.redis.eval(
                TOKEN_BUCKET_LUA,
                1,
                key,
                str(capacity),
                repr(refill_per_ms),
                str(cost),
                now_ms,
                "120000",
                "1" if force else "0",
            )
        except RateLimitError:
            raise
        except Exception as exc:
            raise GatewayUnavailable("rate limiter is unavailable") from exc
        return _decision(raw)


def _decision(raw: object) -> LimitDecision:
    if not isinstance(raw, list | tuple) or len(raw) < 3:
        raise GatewayUnavailable("rate limiter returned an unexpected result")
    allowed = int(raw[0]) == 1
    remaining = float(raw[1])
    retry_ms = float(raw[2])
    return LimitDecision(
        allowed=allowed,
        remaining=remaining,
        retry_after_seconds=retry_ms / 1000,
    )
