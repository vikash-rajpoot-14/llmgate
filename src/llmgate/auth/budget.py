"""Per-key USD budgets over a rolling 30-day window."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llmgate.auth.keys import budget_window
from llmgate.db.models import ApiKey
from llmgate.db.session import session_scope
from llmgate.errors import BudgetExceededError


def _as_decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class BudgetService:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def ensure_within_budget(self, key_id: str) -> None:
        async with session_scope(self.sessions) as session:
            row = await self._lock(session, key_id)
            if row is None or row.budget_usd is None:
                return
            self._reset_if_due(row)
            if _as_decimal(row.spent_usd) >= _as_decimal(row.budget_usd):
                raise BudgetExceededError("Monthly budget exceeded for this API key")

    async def charge(self, key_id: str | None, amount: Decimal) -> None:
        if key_id is None or amount <= 0:
            return
        async with session_scope(self.sessions) as session:
            row = await self._lock(session, key_id)
            if row is None:
                return
            self._reset_if_due(row)
            row.spent_usd = _as_decimal(row.spent_usd) + amount

    async def _lock(self, session: AsyncSession, key_id: str) -> ApiKey | None:
        statement = select(ApiKey).where(ApiKey.id == key_id)
        bind = session.bind
        if bind is not None and bind.dialect.name == "postgresql":
            statement = statement.with_for_update()
        result = await session.execute(statement)
        return result.scalar_one_or_none()

    def _reset_if_due(self, row: ApiKey) -> None:
        started = _as_utc(row.budget_period_start)
        if datetime.now(UTC) - started < budget_window():
            return
        row.spent_usd = Decimal("0")
        row.budget_period_start = datetime.now(UTC)
