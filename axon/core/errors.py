from collections.abc import Iterator
from contextlib import contextmanager


class AxonError(Exception):
    """Base exception for all Axon errors."""


class ValidationError(AxonError):
    """Raised when supplied data fails validation."""


class ConfigurationError(ValidationError):
    """Raised when a setting is invalid or conflicts with another."""


class MissingConfigurationError(ConfigurationError):
    """Raised when a required setting is missing."""


class AxonTimeoutError(AxonError):
    """Raised when an operation exceeds its deadline."""


class AxonConnectionError(AxonError):
    """Raised when a connection fails during an operation."""


# Convert a failure once, including when a checkpoint stores it for later.
def as_axon_error(error: Exception, operation: str, *, error_type: type[AxonError] = AxonError) -> AxonError:
    if isinstance(error, AxonError):
        return error

    if isinstance(error, TimeoutError):
        failure = AxonTimeoutError(f"{operation} timed out.")
    elif isinstance(error, ConnectionError):
        failure = AxonConnectionError(f"{operation} failed due to a connection error.")
    else:
        failure = error_type(f"{operation} failed ({type(error).__name__}).")

    failure.__cause__ = error  # Future.set_exception() has no 'raise from' syntax.
    return failure


# Translate SDK failures while allowing cancellation and process exits to propagate.
@contextmanager
def axon_errors(operation: str, *, error_type: type[AxonError] = AxonError) -> Iterator[None]:
    try:
        yield
    except AxonError:
        raise  # Preserve the original exception and traceback.
    except Exception as error:
        raise as_axon_error(error, operation, error_type=error_type) from error
