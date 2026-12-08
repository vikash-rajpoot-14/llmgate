"""Hashed virtual API keys.

The bearer token is hashed with SHA-256 and looked up in ``api_keys``.
This happens before injection, rate limits, and the provider call.
"""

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
    """Key fields copied out of the session so callers can use them after commit.

    models empty means the allowlist is open. The hash and the secret are not on this object.
    """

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
    """SHA-256 the plaintext key. This digest is what Postgres stores.

    Args:
        raw: Full lg_... secret.

    Returns:
        64 hex characters.

    Raises:
        Nothing.
    """
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    """Mint a new secret. Prefix lg_ makes keys recognizable in logs and the CLI.

    Returns:
        lg_ plus urlsafe random bytes. Shown to the operator once.

    Raises:
        Nothing.
    """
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
    """Create, look up, and revoke virtual keys.

    authenticate returns None for unknown or revoked keys. The gateway turns that into 401.
    """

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
        """Insert a key and return its metadata plus the plaintext secret.

        Args:
            name: Label stored in the clear.
            rpm_limit: Requests per minute for the token bucket.
            tpm_limit: Tokens per minute for the token bucket.
            budget_usd: Cap for the 30-day window, or None for unlimited.
            models: Allowlist. Empty allows every model.
            raw_key: Use this secret instead of generating one. The demo seed does that.

        Returns:
            Tuple of KeyInfo and the plaintext secret.

        Raises:
            Nothing.
        """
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
        """Resolve a bearer token to a live key.

        Args:
            raw: Plaintext secret from the Authorization header.

        Returns:
            KeyInfo, or None if the hash is unknown or the key is revoked.

        Raises:
            Nothing.
        """
        row = await self._by_hash(hash_api_key(raw))
        if row is None or not row.is_active:
            return None
        return _info(row)

    async def get(self, key_id: str) -> KeyInfo | None:
        """Load one key by id, including revoked keys.

        Args:
            key_id: Primary key.

        Returns:
            KeyInfo or None.

        Raises:
            Nothing.
        """
        async with session_scope(self.sessions) as session:
            row = await session.get(ApiKey, key_id)
            return None if row is None else _info(row)

    async def list_keys(self) -> list[KeyInfo]:
        """Return every key, newest first.

        Returns:
            KeyInfo rows. Secrets are not included.

        Raises:
            Nothing.
        """
        async with session_scope(self.sessions) as session:
            result = await session.execute(select(ApiKey).order_by(ApiKey.created_at.desc()))
            return [_info(row) for row in result.scalars()]

    async def revoke(self, key_id: str) -> bool:
        """Set is_active false and revoked_at to now.

        Args:
            key_id: Primary key.

        Returns:
            False when the row is missing or already revoked.

        Raises:
            Nothing.
        """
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
    """True when the allowlist is empty or contains model.

    Args:
        key: Authenticated key.
        model: Public model name from the request.

    Returns:
        Whether the gateway should accept this model for the key.

    Raises:
        Nothing.
    """
    if not key.models:
        return True
    return model in key.models


def budget_window() -> timedelta:
    """Length of a budget period.

    Returns:
        30 days. Not a calendar month.

    Raises:
        Nothing.
    """
    return timedelta(days=30)
