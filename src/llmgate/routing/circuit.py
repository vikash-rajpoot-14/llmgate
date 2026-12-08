"""Per-process circuit breaker. State is not shared across workers."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from enum import Enum

from llmgate.config import Settings
from llmgate.errors import CircuitOpenError


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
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
        async with self._lock:
            now = self._clock()
            if self.state is CircuitState.OPEN:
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
        async with self._lock:
            self.failures = 0
            self.half_open_inflight = 0
            self.state = CircuitState.CLOSED

    async def record_failure(self) -> None:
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
    def __init__(self, settings: Settings, clock: Callable[[], float] | None = None) -> None:
        self._settings = settings
        self._clock = clock or time.monotonic
        self._breakers: dict[str, CircuitBreaker] = {}

    def for_provider(self, name: str) -> CircuitBreaker:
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
        return {name: breaker.state.value for name, breaker in self._breakers.items()}
