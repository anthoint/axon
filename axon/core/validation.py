from pathlib import Path
from sys import float_info

from .errors import (
    AxonError,
    ConfigurationError,
    MissingConfigurationError,
    ValidationError,
)


# Reject empty or whitespace-only text while preserving the original string.
def require_text(value: object, message: str, *, error_type: type[AxonError] = ValidationError) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error_type(message)
    return value


# Look up a required value without rejecting valid values such as False or zero.
def require_key[T](mapping: dict[str, T], name: str, category: str) -> T:
    validate_config_text(name, f"{category} name")
    value = mapping.get(name)

    if value is None:
        raise MissingConfigurationError(f"Unknown {category}: {name}.")

    return value


# Report invalid setting text as a configuration error.
def validate_config_text(value: object, name: str) -> None:
    require_text(value, f"{name} must be a non-empty string.", error_type=ConfigurationError)


# Check resolved settings supplied directly instead of through a dictionary.
def validate_config_type(value: object, name: str, expected: type) -> None:
    if not isinstance(value, expected):
        raise ConfigurationError(f"{name} must be an instance of {expected.__name__}.")


# Convert a storage setting to a path without accessing the filesystem.
def require_config_path(value: str | Path, name: str) -> Path:
    if isinstance(value, Path):
        return value

    if isinstance(value, str):
        validate_config_text(value, name)

    try:
        return Path(value)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"{name} must be a string or Path.") from error


# Require a real boolean so strings such as 'false' cannot enable a feature.
def validate_config_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean.")


# Require an integer at or above the setting's minimum, excluding booleans.
def validate_config_int(value: object, name: str, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ConfigurationError(f"{name} must be an integer of at least {minimum}.")


# Accept finite numbers and convert integer inputs to the float expected by providers.
def require_config_float(value: object, name: str, *, allow_zero: bool = False, maximum: float | None = None) -> float:
    if type(value) not in (int, float) or not 0 <= value <= float_info.max or (value == 0 and not allow_zero):
        requirement = "non-negative" if allow_zero else "positive"
        raise ConfigurationError(f"{name} must be a finite {requirement} number.")

    if maximum is not None and value > maximum:
        raise ConfigurationError(f"{name} must be at most {maximum}.")

    return float(value)


# Keep durations within the finite range of the event loop's clock.
def validate_config_duration(value: object, name: str, *, allow_zero: bool = False) -> None:
    require_config_float(value, f"{name} (seconds)", allow_zero=allow_zero)


# Check the public TypedDict keys before unpacking a section into a dataclass.
def validate_config_section(value: object, path: str, schema: type) -> None:
    if not isinstance(value, dict):
        raise ConfigurationError(f"'{path}' must be a dictionary.")

    for key in value:
        if key not in schema.__annotations__:
            raise ConfigurationError(f"Unknown setting '{path}.{key}'.")


# Check that the selected backend and its API settings agree.
def validate_model_api(backend: str, api: object, *, local_backend: str, api_backend: str) -> None:
    validate_config_text(backend, "Backend")

    # Only the API backend requires this section.
    if api is None:
        if backend == api_backend:
            raise MissingConfigurationError("Missing API settings.")
    elif backend == local_backend:
        raise ConfigurationError("Local backend received API settings.")
    elif not isinstance(api, dict):
        raise ConfigurationError("API settings must be a dictionary.")
    elif "provider" not in api:
        raise MissingConfigurationError("Missing API provider.")
