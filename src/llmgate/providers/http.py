"""Shared HTTP error mapping for provider adapters."""

from __future__ import annotations

from typing import Any

import httpx

from llmgate.errors import NonRetryableProviderError, RetryableProviderError

_RETRYABLE_STATUS = {408, 409, 429}


def json_object(response: httpx.Response, provider: str) -> dict[str, Any]:
    try:
        data: Any = response.json()
    except Exception as exc:
        raise RetryableProviderError(
            "upstream returned a body that is not JSON",
            provider=provider,
            status_code=502,
        ) from exc
    if not isinstance(data, dict):
        raise RetryableProviderError(
            "upstream returned a JSON value that is not an object",
            provider=provider,
            status_code=502,
        )
    return data


def raise_for_status(response: httpx.Response, provider: str) -> None:
    if response.status_code < 400:
        return
    message = _error_message(response)
    retryable = response.status_code in _RETRYABLE_STATUS or response.status_code >= 500
    if retryable:
        raise RetryableProviderError(message, provider=provider, status_code=response.status_code)
    raise NonRetryableProviderError(message, provider=provider, status_code=response.status_code)


def _error_message(response: httpx.Response) -> str:
    try:
        data: Any = response.json()
    except Exception:
        return response.text[:500] or f"upstream status {response.status_code}"
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str):
                return message
        if isinstance(error, str):
            return error
        direct = data.get("message")
        if isinstance(direct, str):
            return direct
    return response.text[:500] or f"upstream status {response.status_code}"


def map_transport(exc: Exception, provider: str) -> RetryableProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return RetryableProviderError("upstream timed out", provider=provider, status_code=504)
    return RetryableProviderError(str(exc) or exc.__class__.__name__, provider=provider, status_code=503)
