"""Exact and semantic response caches.

The gateway checks the exact hash first and the vector index second,
only when the request is eligible. Both live in Redis.
"""
