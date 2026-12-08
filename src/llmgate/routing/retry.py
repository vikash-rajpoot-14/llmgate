"""Exponential backoff with equal jitter."""

from __future__ import annotations

from collections.abc import Callable


def backoff_seconds(
    attempt: int,
    *,
    base: float,
    maximum: float,
    rng: Callable[[], float],
) -> float:
    """``attempt`` is the 1-based count of failures so far."""
    delay = float(min(maximum, base * (2 ** (attempt - 1))))
    return (delay * 0.5) + (rng() * delay * 0.5)
