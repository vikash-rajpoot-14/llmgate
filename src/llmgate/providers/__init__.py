"""Provider adapters that speak the OpenAI schema.

The router calls these after a cache miss. Each adapter hides the upstream
wire format and yields OpenAI-shaped JSON or SSE chunks.
"""
