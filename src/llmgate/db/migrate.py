"""Apply Alembic migrations without nesting event loops.

The lifespan calls ``upgrade_database_async`` when ``LLMGATE_RUN_MIGRATIONS``
is true, before the first request is served.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config


def find_alembic_ini() -> Path:
    """Locate alembic.ini from the working directory or next to the repository root.

    Returns:
        Path to the ini file.

    Raises:
        FileNotFoundError when neither candidate exists. The Docker image keeps it at /app.
    """
    candidates = [
        Path.cwd() / "alembic.ini",
        Path(__file__).resolve().parents[3] / "alembic.ini",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("alembic.ini was not found in the working directory or repository root")


def upgrade_database() -> None:
    """Run alembic upgrade head. Safe to call from a worker thread, not from a running event loop.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    config = Config(str(find_alembic_ini()))
    command.upgrade(config, "head")


async def upgrade_database_async() -> None:
    """Run upgrade_database in a thread so uvicorn's loop stays free.

    Returns:
        None after migrations finish.

    Raises:
        Whatever Alembic raises, including a down database.
    """
    await asyncio.to_thread(upgrade_database)
