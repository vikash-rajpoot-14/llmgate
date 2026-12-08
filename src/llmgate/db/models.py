"""Postgres tables for virtual keys and usage.

``ApiKey`` is read on every authenticated request. ``UsageRecord`` is
appended after the response is known.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from llmgate.db.base import Base


class ApiKey(Base):
    """One virtual key. key_hash is unique. models_csv empty means no allowlist.

    budget_usd NULL is unlimited. spent_usd resets when the 30-day window rolls.
    """

    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    key_prefix: Mapped[str] = mapped_column(String(16))
    rpm_limit: Mapped[int] = mapped_column(Integer)
    tpm_limit: Mapped[int] = mapped_column(Integer)
    budget_usd: Mapped[Decimal | None] = mapped_column(Numeric(16, 8), nullable=True)
    spent_usd: Mapped[Decimal] = mapped_column(Numeric(16, 8))
    budget_period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    models_csv: Mapped[str] = mapped_column(Text, default="")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class UsageRecord(Base):
    """One completed gateway call. Cache hits are rows with cost_usd 0.

    This is the source for the admin usage API and the CLI. Prometheus is a separate counter.
    """

    __tablename__ = "usage_records"
    __table_args__ = (Index("ix_usage_created_key", "created_at", "api_key_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64))
    api_key_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    model: Mapped[str] = mapped_column(String(200))
    provider: Mapped[str] = mapped_column(String(64))
    prompt_tokens: Mapped[int] = mapped_column(Integer)
    completion_tokens: Mapped[int] = mapped_column(Integer)
    total_tokens: Mapped[int] = mapped_column(Integer)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(16, 8))
    latency_ms: Mapped[float] = mapped_column(Float)
    cache_status: Mapped[str] = mapped_column(String(16))
    status_code: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
