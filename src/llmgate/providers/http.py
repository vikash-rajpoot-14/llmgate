"""Shared HTTP error mapping for provider adapters.

2xx continues. 429 and 5xx become retryable. Other 4xx do not, so the
router will not hide a bad prompt behind a fallback.
"""

from __future__ import annotations

from typing import Any

import httpx

from llmgate.errors import NonRetryableProviderError, RetryableProviderError

_RETRYABLE_STATUS = {408, 409, 429}


def json_object(response: httpx.Response, provider: str) -> dict[str, Any]:
    """Parse a provider body and require a JSON object.

    Args:
        response: Finished httpx response.
        provider: Name used in the error.

    Returns:
        Dict.

    Raises:
        RetryableProviderError when the body is not a JSON object. Treated as retryable because it is an upstream bug.
    """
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
    """Map HTTP status to a provider error. 2xx returns.

    Args:
        response: Finished response.
        provider: Adapter name.

    Returns:
        None.

    Raises:
        RetryableProviderError for 408, 409, 429, and 5xx. NonRetryableProviderError otherwise.
    """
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
    """Turn httpx timeouts and connection errors into retryable provider errors.

    Args:
        exc: TimeoutException or other HTTPError.
        provider: Adapter name.

    Returns:
        RetryableProviderError. Timeouts use status 504.

    Raises:
        Nothing.
    """
    if isinstance(exc, httpx.TimeoutException):
        return RetryableProviderError("upstream timed out", provider=provider, status_code=504)
    return RetryableProviderError(str(exc) or exc.__class__.__name__, provider=provider, status_code=503)
