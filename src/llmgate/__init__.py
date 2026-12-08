"""LLMGate, an OpenAI-compatible gateway.

A client calls ``/v1/chat/completions``. ``api.routes`` hands the body to
``services.gateway.GatewayService``, which authenticates, caches, and calls
``routing.router``. This package is that process. ``__version__`` is the
release string on the FastAPI app and the user agent is not customized.
"""

__version__ = "0.1.0"
