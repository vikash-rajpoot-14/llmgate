"""Structured JSON logs. Prompt bodies are not written.

The middleware logs the access line. ``GatewayService._finish`` logs model,
tokens, cache status, and the key prefix.
"""

from __future__ import annotations

import logging
from typing import Any

import structlog


def configure_logging(level: str) -> None:
    """Send structlog records as one JSON object per line.

    Args:
        level: Name such as INFO. Unknown names fall back to INFO.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    numeric = getattr(logging, level.upper(), logging.INFO)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric),
        cache_logger_on_first_use=False,
    )


def get_logger() -> Any:
    """Return the process logger. Bind request_id in middleware before you log.

    Returns:
        A structlog bound logger.

    Raises:
        Nothing.
    """
    return structlog.get_logger()
