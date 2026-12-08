"""Per-key USD budgets over a rolling 30-day window.

``GatewayService._authorize`` calls ``ensure_within_budget`` before the
provider. ``_finish`` calls ``charge`` after, and only when cost is above
zero. A cache hit records usage with cost 0, so it does not move ``spent_usd``.
The check and the charge are two transactions: one in-flight request that
starts under the cap can finish a few cents over it.
"""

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
    """Read and increment ``api_keys.spent_usd``.

    ``budget_usd is None`` means unlimited. Postgres takes a row lock so two
    concurrent requests cannot both pass the check on a stale spend.
    """

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def ensure_within_budget(self, key_id: str) -> None:
        """Reject the call when this period's spend is already at the cap.

        Raises:
            BudgetExceededError: ``spent_usd >= budget_usd`` after any 30-day reset.
        """
        async with session_scope(self.sessions) as session:
            row = await self._lock(session, key_id)
            if row is None or row.budget_usd is None:
                return
            self._reset_if_due(row)
            if _as_decimal(row.spent_usd) >= _as_decimal(row.budget_usd):
                raise BudgetExceededError("Monthly budget exceeded for this API key")

    async def charge(self, key_id: str | None, amount: Decimal) -> None:
        """Add ``amount`` to spend. Zero and missing keys are no-ops.

        Called only for provider calls. Cache hits pass cost 0 and return here.
        """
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
        # sqlite (unit tests) has no row locks. Postgres does, and that is the race we care about.
        if bind is not None and bind.dialect.name == "postgresql":
            statement = statement.with_for_update()
        result = await session.execute(statement)
        return result.scalar_one_or_none()

    def _reset_if_due(self, row: ApiKey) -> None:
        started = _as_utc(row.budget_period_start)
        # Window is 30 days from budget_period_start, not a calendar month.
        if datetime.now(UTC) - started < budget_window():
            return
        row.spent_usd = Decimal("0")
        row.budget_period_start = datetime.now(UTC)
