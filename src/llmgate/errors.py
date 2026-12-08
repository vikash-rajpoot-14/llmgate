"""Errors rendered in the OpenAI error envelope.

Anything the pipeline wants the client to see subclasses ``GatewayError``.
The app exception handler maps it to ``{"error": {...}}`` and a status code.
Provider errors are the same family so the router can tell retryable from not.
"""

from __future__ import annotations


class GatewayError(Exception):
    """Base error for requests the gateway can explain to a client."""

    status_code = 500
    error_type = "api_error"
    code = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class InvalidRequestError(GatewayError):
    """400 invalid_request_error. The body is not a chat or embeddings request."""

    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_request"


class AuthenticationError(GatewayError):
    """401. Missing bearer token, unknown key, or bad admin token."""

    status_code = 401
    error_type = "authentication_error"
    code = "invalid_api_key"


class ModelNotAllowedError(GatewayError):
    """403. The key's allowlist does not include this model."""

    status_code = 403
    error_type = "permission_error"
    code = "model_not_allowed"


class RateLimitError(GatewayError):
    """429. The RPM or TPM bucket could not cover this call. retry_after is seconds."""

    status_code = 429
    error_type = "rate_limit_error"
    code = "rate_limit_exceeded"

    def __init__(self, message: str, *, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class BudgetExceededError(GatewayError):
    """402. spent_usd is already at the key's 30-day cap."""

    status_code = 402
    error_type = "insufficient_quota"
    code = "budget_exceeded"


class InjectionBlockedError(GatewayError):
    """400 injection_detected. Policy is block and the score cleared the threshold."""

    status_code = 400
    error_type = "invalid_request_error"
    code = "injection_detected"


class ProviderError(GatewayError):
    """Failure talking to an upstream provider."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
        code: str | None = None,
    ) -> None:
        resolved = status_code if status_code is not None else (503 if retryable else 502)
        super().__init__(
            message,
            status_code=resolved,
            code=code or ("provider_unavailable" if retryable else "provider_error"),
        )
        self.provider = provider
        self.retryable = retryable


class RetryableProviderError(ProviderError):
    """Upstream timeout, network error, 429, or 5xx. The router may retry or fall back."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            retryable=True,
            code=code,
        )


class NonRetryableProviderError(ProviderError):
    """Upstream 4xx that is the client's fault, or a provider that cannot do this operation."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code if status_code is not None else 400,
            retryable=False,
            code=code,
        )


class CircuitOpenError(RetryableProviderError):
    """503 circuit_open. This provider's breaker is open or its half-open slot is taken."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message, provider=provider, status_code=503, code="circuit_open")


class AllProvidersFailed(GatewayError):
    """503. Every target in the fallback chain failed or was not configured."""

    status_code = 503
    error_type = "api_error"
    code = "all_providers_failed"

    def __init__(self, reasons: list[str]) -> None:
        message = "; ".join(reasons) if reasons else "no provider available"
        super().__init__(message)
        self.reasons = reasons


class GatewayUnavailable(GatewayError):
    """503. A dependency such as the rate-limit Redis script could not be used."""

    status_code = 503
    error_type = "api_error"
    code = "gateway_unavailable"


def error_payload(exc: GatewayError) -> dict[str, object]:
    """Build the OpenAI error object the client sees.

    Args:
        exc: Gateway error that already has status, type, and code.

    Returns:
        Dict shaped as {"error": {message, type, param, code}}.

    Raises:
        Nothing.
    """
    return {
        "error": {
            "message": exc.message,
            "type": exc.error_type,
            "param": None,
            "code": exc.code,
        }
    }
