"""Per-process circuit breaker in front of each provider.

``Router._retry`` calls ``before_call`` then ``record_success`` or
``record_failure``. State is memory in this worker, not Redis, so two
uvicorn workers can disagree about whether OpenAI is down.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from enum import Enum

from llmgate.config import Settings
from llmgate.errors import CircuitOpenError


class CircuitState(Enum):
    """Three states. Closed is healthy. Open fails fast. Half-open is the trial call."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Counts retryable failures for one provider name.

    A 400 does not come here as a failure. ``Router`` records success for
    those so a bad prompt cannot open the breaker.
    """

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int,
        recovery_seconds: float,
        half_open_max: int,
        clock: Callable[[], float],
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self.half_open_max = half_open_max
        self._clock = clock
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.opened_at = 0.0
        self.half_open_inflight = 0
        self._lock = asyncio.Lock()

    async def before_call(self) -> None:
        """Allow the call, or raise if the breaker should fail fast.

        Raises:
            CircuitOpenError: Still inside the recovery window, or the half-open
                trial slots are already taken.
        """
        async with self._lock:
            now = self._clock()
            if self.state is CircuitState.OPEN:
                # Recovery window elapsed: let a single trial through (half-open).
                if now - self.opened_at < self.recovery_seconds:
                    raise CircuitOpenError(f"circuit open for {self.name}", provider=self.name)
                self.state = CircuitState.HALF_OPEN
                self.half_open_inflight = 0
            if self.state is CircuitState.HALF_OPEN:
                if self.half_open_inflight >= self.half_open_max:
                    raise CircuitOpenError(
                        f"circuit half-open for {self.name}",
                        provider=self.name,
                    )
                self.half_open_inflight += 1

    async def record_success(self) -> None:
        """Close the breaker. A successful half-open trial lands here too."""
        async with self._lock:
            self.failures = 0
            self.half_open_inflight = 0
            self.state = CircuitState.CLOSED

    async def record_failure(self) -> None:
        """Count one retryable failure. Half-open fails straight back to open."""
        async with self._lock:
            self.failures += 1
            if self.state is CircuitState.HALF_OPEN:
                self.half_open_inflight = max(0, self.half_open_inflight - 1)
                self.state = CircuitState.OPEN
                self.opened_at = self._clock()
                return
            if self.failures >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self.opened_at = self._clock()


class CircuitBreakerRegistry:
    """One breaker per provider name, created on first use.

    Args:
        settings: Threshold and recovery window.
        clock: Injectable monotonic clock. Tests move it by hand.
    """

    def __init__(self, settings: Settings, clock: Callable[[], float] | None = None) -> None:
        self._settings = settings
        self._clock = clock or time.monotonic
        self._breakers: dict[str, CircuitBreaker] = {}

    def for_provider(self, name: str) -> CircuitBreaker:
        """Return the breaker for ``name``, creating it from settings if needed."""
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(
                name,
                failure_threshold=self._settings.circuit_failure_threshold,
                recovery_seconds=self._settings.circuit_recovery_seconds,
                half_open_max=self._settings.circuit_half_open_max,
                clock=self._clock,
            )
            self._breakers[name] = breaker
        return breaker

    def snapshot(self) -> dict[str, str]:
        """Map provider name to ``closed``, ``open``, or ``half_open`` for metrics."""
        return {name: breaker.state.value for name, breaker in self._breakers.items()}
