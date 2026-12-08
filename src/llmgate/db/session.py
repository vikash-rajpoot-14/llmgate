"""Async engine helpers that also work with the sqlite test suite.

Request code uses ``session_scope`` so a failed insert rolls back. ``/readyz``
uses ``ping_database``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from llmgate.db.base import Base


def make_engine(url: str) -> AsyncEngine:
    """Open an async engine. sqlite uses one shared connection so in-memory tests see one schema.

    Args:
        url: SQLAlchemy URL, asyncpg or aiosqlite.

    Returns:
        AsyncEngine.

    Raises:
        Nothing.
    """
    if url.startswith("sqlite"):
        return create_async_engine(
            url,
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
    return create_async_engine(url, pool_pre_ping=True)


def make_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Session factory that keeps attributes loaded after commit.

    Args:
        engine: From make_engine.

    Returns:
        async_sessionmaker.

    Raises:
        Nothing.
    """
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_schema(engine: AsyncEngine) -> None:
    """Create tables from the models. Used by sqlite tests and the CLI. Postgres in Compose uses Alembic.

    Args:
        engine: Target engine.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


async def ping_database(factory: async_sessionmaker[AsyncSession]) -> bool:
    """SELECT 1. /readyz uses this.

    Args:
        factory: Session factory.

    Returns:
        False on any exception, True on success.

    Raises:
        Nothing.
    """
    try:
        async with factory() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Session that commits on success and rolls back on error.

    Args:
        factory: Session factory.

    Returns:
        Async iterator yielding one AsyncSession.

    Raises:
        Re-raises the original error after rollback.
    """
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()
