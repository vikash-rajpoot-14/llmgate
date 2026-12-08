"""Apply Alembic migrations without nesting event loops."""

from __future__ import annotations

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config


def find_alembic_ini() -> Path:
    candidates = [
        Path.cwd() / "alembic.ini",
        Path(__file__).resolve().parents[3] / "alembic.ini",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("alembic.ini was not found in the working directory or repository root")


def upgrade_database() -> None:
    config = Config(str(find_alembic_ini()))
    command.upgrade(config, "head")


async def upgrade_database_async() -> None:
    await asyncio.to_thread(upgrade_database)
