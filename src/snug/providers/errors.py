"""Provider errors, mapped to a small fixed set of types.

Each keeps the provider's original message, HTTP status and raw payload for
debugging. ``error_type`` is the short name stored in the request log.
"""

from typing import Any


class ProviderError(Exception):
    error_type = "unknown"

    def __init__(self, message: str, *, status: int | None = None, raw: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.raw = raw


class AuthenticationError(ProviderError):
    error_type = "authentication"


class RateLimitedError(ProviderError):
    error_type = "rate_limited"


class OutOfCreditsError(ProviderError):
    error_type = "out_of_credits"


class InvalidRequestError(ProviderError):
    error_type = "invalid_request"


class ContentFilteredError(ProviderError):
    error_type = "content_filtered"


class ProviderUnavailableError(ProviderError):
    error_type = "provider_unavailable"


class ProviderTimeoutError(ProviderError):
    error_type = "timeout"


class NotSupportedError(ProviderError):
    """The adapter or endpoint does not offer this operation (e.g. batch)."""

    error_type = "not_supported"


# Worth retrying with backoff, but only before the first streamed token.
RETRYABLE = (RateLimitedError, ProviderUnavailableError, ProviderTimeoutError)
