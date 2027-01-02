from collections import defaultdict
from collections.abc import Callable

from .errors import AxonError, ConfigurationError, MissingConfigurationError
from .validation import validate_config_text


# Keep handler registration separate from each model's permissions.
class CapabilityRegistry:
    # Start with no registered handlers or model grants.
    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., object]] = {}  # Handlers by capability name.
        self._grants: defaultdict[str, set[str]] = defaultdict(set)  # Capability names by model.

    # Register a callable without giving any model access.
    def register(self, name: str, handler: Callable[..., object]) -> None:
        validate_config_text(name, "Capability name")
        if not callable(handler):
            raise ConfigurationError(f"Handler for '{name}' must be callable.")

        # Replacing a handler would silently change existing grants.
        if name in self._handlers:
            raise ConfigurationError(f"Capability '{name}' is already registered.")

        self._handlers[name] = handler

    # Resolve a capability name to the developer's handler.
    def resolve(self, name: str) -> Callable[..., object]:
        validate_config_text(name, "Capability name")
        handler = self._handlers.get(name)

        if handler is None:
            raise MissingConfigurationError(f"Unknown capability '{name}'.")

        return handler

    # Verify the capability exists before adding it to a model's grants.
    def grant(self, name: str, *, model: str) -> None:
        validate_config_text(model, "Model name")

        self.resolve(name)
        self._grants[model].add(name)

    # Freeze a model's grants for the duration of a request.
    def granted_names(self, model: str) -> frozenset[str]:
        validate_config_text(model, "Model name")
        return frozenset(self._grants.get(model, ()))

    # Check the model's permission before returning a handler.
    def resolve_granted(self, name: str, *, model: str) -> Callable[..., object]:
        validate_config_text(model, "Model name")
        handler = self.resolve(name)

        if name not in self._grants.get(model, ()):
            raise AxonError(f"Model '{model}' has no access to '{name}'.")

        return handler
