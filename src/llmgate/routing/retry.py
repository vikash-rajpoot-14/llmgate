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
    """Sleep time after a failed attempt, with equal jitter.

    Full jitter would be ``random(0, delay)`` and can be zero, which retries
    in a tight loop. Equal jitter keeps at least half the backoff:
    ``delay/2 + random(0, delay/2)``.

    Args:
        attempt: 1-based count of failures so far. Attempt 1 uses ``base``.
        base: Seconds for the first backoff.
        maximum: Cap so a long outage does not wait minutes inside one request.
        rng: Returns a float in ``[0, 1]``. Tests pass a constant.

    Returns:
        Seconds to sleep. Never negative.

    Raises:
        Nothing.
    """
    # 0.2, 0.4, 0.8, ... until ``maximum``.
    delay = float(min(maximum, base * (2 ** (attempt - 1))))
    return (delay * 0.5) + (rng() * delay * 0.5)
