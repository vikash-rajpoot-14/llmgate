"""Hashed virtual API keys."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llmgate.db.models import ApiKey
from llmgate.db.session import session_scope


@dataclass(frozen=True)
class KeyInfo:
    id: str
    name: str
    prefix: str
    rpm_limit: int
    tpm_limit: int
    budget_usd: Decimal | None
    spent_usd: Decimal
    models: tuple[str, ...]
    is_active: bool


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    return "lg_" + secrets.token_urlsafe(32)


def _decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _models(csv: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in csv.split(",") if part.strip())


def _info(row: ApiKey) -> KeyInfo:
    budget = None if row.budget_usd is None else _decimal(row.budget_usd)
    return KeyInfo(
        id=row.id,
        name=row.name,
        prefix=row.key_prefix,
        rpm_limit=row.rpm_limit,
        tpm_limit=row.tpm_limit,
        budget_usd=budget,
        spent_usd=_decimal(row.spent_usd),
        models=_models(row.models_csv or ""),
        is_active=row.is_active,
    )


class KeyService:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def create(
        self,
        *,
        name: str,
        rpm_limit: int,
        tpm_limit: int,
        budget_usd: Decimal | None,
        models: list[str],
        raw_key: str | None = None,
    ) -> tuple[KeyInfo, str]:
        raw = raw_key or generate_api_key()
        now = datetime.now(UTC)
        row = ApiKey(
            id=str(uuid.uuid4()),
            name=name,
            key_hash=hash_api_key(raw),
            key_prefix=raw[:12],
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            budget_usd=budget_usd,
            spent_usd=Decimal("0"),
            budget_period_start=now,
            models_csv=",".join(models),
            is_active=True,
            created_at=now,
            revoked_at=None,
        )
        async with session_scope(self.sessions) as session:
            session.add(row)
        return _info(row), raw

    async def authenticate(self, raw: str) -> KeyInfo | None:
        row = await self._by_hash(hash_api_key(raw))
        if row is None or not row.is_active:
            return None
        return _info(row)

    async def get(self, key_id: str) -> KeyInfo | None:
        async with session_scope(self.sessions) as session:
            row = await session.get(ApiKey, key_id)
            return None if row is None else _info(row)

    async def list_keys(self) -> list[KeyInfo]:
        async with session_scope(self.sessions) as session:
            result = await session.execute(select(ApiKey).order_by(ApiKey.created_at.desc()))
            return [_info(row) for row in result.scalars()]

    async def revoke(self, key_id: str) -> bool:
        async with session_scope(self.sessions) as session:
            row = await session.get(ApiKey, key_id)
            if row is None or not row.is_active:
                return False
            row.is_active = False
            row.revoked_at = datetime.now(UTC)
            return True

    async def _by_hash(self, digest: str) -> ApiKey | None:
        async with session_scope(self.sessions) as session:
            result = await session.execute(select(ApiKey).where(ApiKey.key_hash == digest))
            return result.scalar_one_or_none()


def model_allowed(key: KeyInfo, model: str) -> bool:
    if not key.models:
        return True
    return model in key.models


def budget_window() -> timedelta:
    return timedelta(days=30)
