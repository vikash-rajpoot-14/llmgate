"""SQLAlchemy declarative base.

Shared by the ORM models and by Alembic's ``target_metadata``.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Declarative base for ApiKey and UsageRecord. Alembic uses Base.metadata."""

    pass
