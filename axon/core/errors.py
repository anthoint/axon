
class AxonError(Exception):
    """Base exception for all Axon-specific errors."""

class InvalidMessageError(AxonError):
    """Raised when a message is invalid."""

class EmptyResponseError(AxonError):
    """Raised when a model returns an empty response."""

class InvalidModelError(AxonError):
    """Raised when a model is incompatible with an operation."""