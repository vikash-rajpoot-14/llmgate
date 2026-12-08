"""Append-only usage ledger.

``GatewayService._finish`` inserts one row per completed call, including
cache hits (those have cost 0). The admin ``/usage`` route and the CLI
read the same table.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llmgate.db.models import UsageRecord
from llmgate.db.session import session_scope


@dataclass(frozen=True)
class ModelUsage:
    """One model row inside a usage summary."""

    model: str
    requests: int
    total_tokens: int
    cost_usd: Decimal


@dataclass(frozen=True)
class UsageSummary:
    """Totals for a time window. cost_usd is the sum of stored estimates, including zeros from cache hits."""

    requests: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: Decimal
    by_model: tuple[ModelUsage, ...]


def _decimal(value: object) -> Decimal:
    if value is None:
        return Decimal("0")
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _int(value: object) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float | Decimal):
        return int(value)
    return 0


class UsageService:
    """Append-only writer and the admin summary query for usage_records."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def record(
        self,
        *,
        request_id: str,
        api_key_id: str | None,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: Decimal,
        latency_ms: float,
        cache_status: str,
        status_code: int,
    ) -> None:
        """Insert one ledger row. Called from GatewayService._finish for hits and misses.

        Args:
            request_id: Gateway request id.
            api_key_id: Key id, or None when auth is disabled.
            model: Public model name.
            provider: Adapter that served the call, or the cached provider.
            prompt_tokens: Provider usage or the character estimate.
            completion_tokens: Provider usage or the character estimate.
            cost_usd: List-price estimate. Zero on a cache hit.
            latency_ms: Wall time inside the gateway, including a cache hit.
            cache_status: hit, semantic, miss, bypass, skip, or off.
            status_code: HTTP status recorded for this completion. Successes are 200.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        row = UsageRecord(
            id=str(uuid.uuid4()),
            request_id=request_id,
            api_key_id=api_key_id,
            model=model,
            provider=provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            cache_status=cache_status,
            status_code=status_code,
            created_at=datetime.now(UTC),
        )
        async with session_scope(self.sessions) as session:
            session.add(row)

    async def summary(self, *, key_id: str | None, hours: int) -> UsageSummary:
        """Aggregate the ledger since now minus hours.

        Args:
            key_id: Optional filter.
            hours: Lookback window.

        Returns:
            UsageSummary including a per-model breakdown.

        Raises:
            Nothing.
        """
        since = datetime.now(UTC) - timedelta(hours=hours)
        async with session_scope(self.sessions) as session:
            totals_stmt = select(
                func.count(UsageRecord.id),
                func.coalesce(func.sum(UsageRecord.prompt_tokens), 0),
                func.coalesce(func.sum(UsageRecord.completion_tokens), 0),
                func.coalesce(func.sum(UsageRecord.cost_usd), 0),
            ).where(UsageRecord.created_at >= since)
            grouped_stmt = (
                select(
                    UsageRecord.model,
                    func.count(UsageRecord.id),
                    func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                    func.coalesce(func.sum(UsageRecord.cost_usd), 0),
                )
                .where(UsageRecord.created_at >= since)
                .group_by(UsageRecord.model)
                .order_by(UsageRecord.model)
            )
            if key_id:
                totals_stmt = totals_stmt.where(UsageRecord.api_key_id == key_id)
                grouped_stmt = grouped_stmt.where(UsageRecord.api_key_id == key_id)
            totals = await session.execute(totals_stmt)
            requests, prompt, completion, cost = totals.one()
            grouped = await session.execute(grouped_stmt)
            by_model = tuple(
                ModelUsage(
                    model=str(model),
                    requests=_int(count),
                    total_tokens=_int(tokens),
                    cost_usd=_decimal(model_cost),
                )
                for model, count, tokens, model_cost in grouped.all()
            )
        return UsageSummary(
            requests=_int(requests),
            prompt_tokens=_int(prompt),
            completion_tokens=_int(completion),
            cost_usd=_decimal(cost),
            by_model=by_model,
        )
