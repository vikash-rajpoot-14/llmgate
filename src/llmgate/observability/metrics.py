"""Prometheus metrics for the gateway process.

``/metrics`` renders this registry. Labels are model, provider, status,
and cache so a dashboard can split hits from misses.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class GatewayMetrics:
    """Counters and histograms for one process. Tests pass their own CollectorRegistry so apps do not clash."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.up = Gauge("llmgate_up", "1 when the process is serving.", registry=self.registry)
        self.up.set(1)
        self.requests = Counter(
            "llmgate_requests_total",
            "Completed and rejected gateway requests.",
            ["model", "provider", "status", "cache"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "llmgate_request_latency_seconds",
            "End-to-end gateway latency.",
            ["model", "cache"],
            registry=self.registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
        )
        self.tokens = Counter(
            "llmgate_tokens_total",
            "Tokens observed on completed requests.",
            ["model", "direction"],
            registry=self.registry,
        )
        self.cost = Counter(
            "llmgate_cost_usd_total",
            "Estimated USD charged to provider list prices. Cache hits add zero.",
            ["model"],
            registry=self.registry,
        )
        self.provider_errors = Counter(
            "llmgate_provider_errors_total",
            "Retryable and terminal provider failures.",
            ["provider", "kind"],
            registry=self.registry,
        )
        self.circuit = Gauge(
            "llmgate_circuit_breaker_open",
            "1 when a provider circuit is open.",
            ["provider"],
            registry=self.registry,
        )

    def render(self) -> bytes:
        """Prometheus exposition text.

        Returns:
            bytes for the /metrics body.

        Raises:
            Nothing.
        """
        return generate_latest(self.registry)

    @property
    def content_type(self) -> str:
        """Content-Type Prometheus expects, including the version parameter.

        Returns:
            The prometheus_client constant.

        Raises:
            Nothing.
        """
        return CONTENT_TYPE_LATEST
