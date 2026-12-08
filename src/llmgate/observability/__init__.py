"""Metrics, traces, and optional Langfuse export.

``_finish`` updates Prometheus and Langfuse after a call. Tracing is
process-wide and only starts when ``LLMGATE_OTEL_ENABLED`` is set.
"""
