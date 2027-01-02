class AxonError(Exception):
    """Base exception for all Axon errors."""


class ValidationError(AxonError):
    """Raised when supplied data fails validation."""


class ConfigurationError(ValidationError):
    """Raised when a setting is invalid or conflicts with another."""


class MissingConfigurationError(ConfigurationError):
    """Raised when a required setting is missing."""
