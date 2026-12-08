"""Model routing, retries, and circuit breakers.

After the cache misses, ``GatewayService`` calls ``Router``. The table
picks the chain. The breaker and the backoff decide whether to try again.
"""
