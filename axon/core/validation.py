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
    value = mapping.get(name)

    if value is None:
        raise MissingConfigurationError(f"Unknown {category}: {name}.")

    return value


# Report invalid setting text as a configuration error.
def validate_config_text(value: object, name: str) -> None:
    require_text(value, f"{name} must be a non-empty string.", error_type=ConfigurationError)


# Require a real boolean so strings such as 'false' cannot enable a feature.
def validate_config_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean.")


# Require an integer above zero and reject boolean.
def validate_positive_int(value: object, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ConfigurationError(f"{name} must be a positive integer.")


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
