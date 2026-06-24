"""Errors raised by the metalins SDK."""


class MetalinsError(Exception):
    """Base class for all SDK errors. Raised directly for generic 4xx
    responses and unexpected status codes."""


class ConfigurationError(MetalinsError):
    """Raised when required client configuration is missing.

    Most notably: no server URL was supplied. After the self-hosting pivot
    the SDK has no default server — you point it at your own Drift Engine
    instance via the ``base_url`` argument or the ``METALINS_BASE_URL``
    environment variable.
    """


class AuthenticationError(MetalinsError):
    """Raised when the API key is missing or invalid (HTTP 401)."""


class AgentNotFound(MetalinsError):
    """Raised when the agent_id doesn't exist or is revoked (HTTP 404)."""


class ServerError(MetalinsError):
    """Raised when the server returns 5xx."""
