"""Typed provider errors with secret-safe messages."""


class ProviderError(RuntimeError):
    """Base class for external provider failures."""


class ProviderConfigurationError(ProviderError):
    """Provider configuration is missing or invalid."""


class ProviderAuthenticationError(ProviderError):
    """Provider credentials were rejected."""


class ProviderRateLimitError(ProviderError):
    """Provider rate limit remained exhausted after retries."""


class ProviderTransientError(ProviderError):
    """Transient provider/network failure remained after retries."""


class ProviderRequestError(ProviderError):
    """Permanent provider request failure."""


class ProviderResponseError(ProviderError):
    """Provider returned a structurally invalid response."""
