"""Request ids on every response, including streaming responses.

Runs before the route. The id it stores on ``scope['state']`` is what
``GatewayService`` puts in the ledger and on ``X-Request-Id``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from llmgate.logging import get_logger

logger = get_logger()

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_QUIET = {"/healthz", "/readyz", "/metrics"}


def valid_request_id(value: str) -> bool:
    """Accept a client request id only when it is short and URL-safe.

    Args:
        value: Raw X-Request-Id header.

    Returns:
        True for 1 to 64 characters of letters, digits, hyphen, or underscore.

    Raises:
        Nothing.
    """
    if not 1 <= len(value) <= 64:
        return False
    return all(char.isalnum() or char in "-_" for char in value)


class RequestContextMiddleware:
    """ASGI middleware that assigns X-Request-Id and writes one access log line.

    Health, readiness, and metrics are not logged. Prompt bodies are not logged.
    Implemented as raw ASGI so streaming responses are not buffered.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        incoming = _header(scope, b"x-request-id")
        request_id = incoming if incoming and valid_request_id(incoming) else uuid.uuid4().hex
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = request_id
        status_code = 500
        started = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = list(message.get("headers") or [])
                if not any(key.lower() == b"x-request-id" for key, _value in headers):
                    headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            path = str(scope.get("path", ""))
            if path not in _QUIET:
                logger.info(
                    "http.request",
                    method=str(scope.get("method", "")),
                    path=path,
                    status=status_code,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    request_id=request_id,
                )


def _header(scope: Scope, name: bytes) -> str:
    headers = scope.get("headers")
    if not isinstance(headers, list):
        return ""
    for key, value in headers:
        if isinstance(key, bytes) and key.lower() == name and isinstance(value, bytes):
            return value.decode("latin-1")
    return ""
