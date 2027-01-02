from dataclasses import MISSING, dataclass, field, fields, replace
from collections.abc import Mapping
from typing import Any, TypedDict
from types import MappingProxyType
from pathlib import Path

from .settings.instance import InstanceConfig, InstanceSettings
from .settings.models import (
    GenerationConfig,
    GenerationSettings,
    ModelConfig,
    ModelSettings,
    ProviderConfig,
    ProviderSettings,
    APIConfig,
    APISettings,
)
from .settings.runtime import (
    CheckpointConfig,
    CheckpointSettings,
    LoggingConfig,
    LoggingSettings,
    RuntimeConfig,
    RuntimeSettings,
    StreamTimeoutConfig,
    StreamTimeoutSettings,
)
from .core.validation import require_config_path, validate_config_section, validate_config_text, validate_config_type, validate_model_api
from .core.errors import ConfigurationError, MissingConfigurationError, axon_errors


_DEFAULT_CHECKPOINTS = {  # Per-attempt limits in seconds.
    "model": CheckpointConfig(timeout=45.0),  # Load the requested model.
    "context": CheckpointConfig(timeout=5.0),  # Prepare a prompt within the token budget.
    "generation": CheckpointConfig(timeout=60.0),  # Generate a reply.
}


# Collect the resolved settings for one Axon client.
@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    instance: InstanceConfig  # Instance identity and storage paths.
    models: Mapping[str, ModelConfig] = field(default_factory=dict)  # Models keyed by alias.
    generation: GenerationConfig = field(default_factory=GenerationConfig)  # Sampling and reply limits.
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)  # Concurrency and timeout policies.
    logging: LoggingConfig = field(default_factory=LoggingConfig)  # Output preferences.
    checkpoints: Mapping[str, CheckpointConfig] = field(default_factory=dict)  # Policies by step name.
    providers: Mapping[str, ProviderConfig] = field(default_factory=dict)  # Adapters by name.

    # Freeze snapshots so callers cannot change a shared configuration.
    @axon_errors("Configuration snapshot", error_type=ConfigurationError)
    def __post_init__(self) -> None:
        validate_config_type(self.instance, "instance", InstanceConfig)
        validate_config_type(self.generation, "generation", GenerationConfig)
        validate_config_type(self.runtime, "runtime", RuntimeConfig)
        validate_config_type(self.logging, "logging", LoggingConfig)

        # Direct Config callers must supply resolved objects for each named entry.
        for section, entries, expected in (
            ("models", self.models, ModelConfig),
            ("providers", self.providers, ProviderConfig),
            ("checkpoints", self.checkpoints, CheckpointConfig),
        ):
            validate_config_type(entries, section, Mapping)
            for name, entry in entries.items():
                validate_config_text(name, f"{section} key")
                validate_config_type(entry, f"{section}.{name}", expected)

        policies = {**_DEFAULT_CHECKPOINTS, **self.checkpoints}  # Overrides win.

        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))
        object.__setattr__(self, "providers", MappingProxyType(dict(self.providers)))
        object.__setattr__(self, "checkpoints", MappingProxyType(policies))


# Accept partial configuration dictionaries from the application.
class ConfigSettings(TypedDict, total=False):
    instance: InstanceSettings
    models: dict[str, ModelSettings]
    generation: GenerationSettings
    runtime: RuntimeSettings
    logging: LoggingSettings
    checkpoints: dict[str, CheckpointSettings]
    providers: dict[str, ProviderSettings]


# Turn nested timeout overrides into separate text and audio policies.
def _resolve_runtime(settings: RuntimeSettings) -> RuntimeConfig:
    validate_config_section(settings, "runtime", RuntimeSettings)
    values: dict[str, Any] = dict(settings)  # Leave the caller's dictionary untouched.

    for key in ("text_stream", "audio_stream"):
        if key in values:
            validate_config_section(values[key], f"runtime.{key}", StreamTimeoutSettings)
            values[key] = StreamTimeoutConfig(**values[key])

    return RuntimeConfig(**values)


# Resolve each storage path relative to the instance directory.
def _resolve_instance(settings: InstanceSettings, *, base_dir: Path) -> InstanceConfig:
    validate_config_section(settings, "instance", InstanceSettings)
    values: dict[str, Any] = dict(settings)
    root = values.pop("directory", "instances/default")
    directory = base_dir / require_config_path(root, "instance.directory")

    # Match public path keys to the private overrides used by InstanceConfig.
    for key in ("model_path", "memory_path", "log_path", "voice_path"):
        if key in values:
            values[f"_{key}"] = directory / require_config_path(values.pop(key), f"instance.{key}")

    return InstanceConfig(directory=directory, **values)


# Choose a backend and validate it against the supplied API settings.
def _resolve_model(name: str, settings: ModelSettings, *, local_backend: str = "pytorch", api_backend: str = "api") -> ModelConfig:
    validate_config_text(name, "Model name")
    path = f"models.{name}"  # Include the model alias in configuration errors.
    validate_config_section(settings, path, ModelSettings)

    values: dict[str, Any] = dict(settings)
    api = values.get("api")  # Optional provider connection details.
    if api is not None:
        validate_config_section(api, f"{path}.api", APISettings)

    default = api_backend if api is not None else local_backend
    backend = values.setdefault("backend", default)  # An explicit selection takes priority.

    validate_model_api(backend, api, local_backend=local_backend, api_backend=api_backend)

    # Convert API settings only after checking the provider and backend.
    if api is not None:
        values["api"] = APIConfig(**api)

    return ModelConfig(**values)


# Preserve built-in checkpoint limits when only some fields change.
def _resolve_checkpoint(name: str, settings: CheckpointSettings) -> CheckpointConfig:
    validate_config_text(name, "Checkpoint name")
    validate_config_section(settings, f"checkpoints.{name}", CheckpointSettings)
    default = _DEFAULT_CHECKPOINTS.get(name)

    # Custom checkpoints start with the generic policy defaults.
    if default is None:
        return CheckpointConfig(**settings)

    return replace(default, **settings)


# Check provider registration fields before building the adapter settings.
def _resolve_provider(name: str, settings: ProviderSettings) -> ProviderConfig:
    validate_config_text(name, "Provider name")

    if not isinstance(settings, dict):
        raise ConfigurationError(f"Provider '{name}' needs a settings dictionary.")

    # Derive required fields from the dataclass so new fields follow the same rules.
    for item in fields(ProviderConfig):
        required = item.default is MISSING and item.default_factory is MISSING

        if required and item.name not in settings:
            raise MissingConfigurationError(f"Provider '{name}' is missing '{item.name}'.")

    # Report unknown keys with the provider name that supplied them.
    for key in settings:
        if key not in ProviderSettings.__annotations__:
            raise ConfigurationError(f"Unknown setting '{key}' for provider '{name}'.")

    return ProviderConfig(**settings)


# Resolve partial settings once or reuse an existing configuration.
@axon_errors("Configuration resolution", error_type=ConfigurationError)
def resolve_config(settings: ConfigSettings | Config | None = None, *, base_dir: Path | None = None) -> Config:
    if isinstance(settings, Config):
        return settings

    if settings is None:
        settings = {}

    if not isinstance(settings, dict):
        raise ConfigurationError("Expected a Config or settings dictionary.")

    # Validate section names and shapes before resolving nested fields.
    for name, section in settings.items():
        if name not in ConfigSettings.__annotations__:
            raise ConfigurationError(f"Unknown configuration section: {name}.")

        if not isinstance(section, dict):
            raise ConfigurationError(f"Section '{name}' must be a dictionary.")

    generation = settings.get("generation", {})
    validate_config_section(generation, "generation", GenerationSettings)
    logging = settings.get("logging", {})
    validate_config_section(logging, "logging", LoggingSettings)

    return Config(
        instance=_resolve_instance(
            settings.get("instance", {}),
            base_dir=Path.cwd() if base_dir is None else require_config_path(base_dir, "base_dir"),
        ),
        models={
            name: _resolve_model(name, options)
            for name, options in settings.get("models", {}).items()
        },
        generation=GenerationConfig(**generation),
        runtime=_resolve_runtime(settings.get("runtime", {})),
        logging=LoggingConfig(**logging),
        checkpoints={
            name: _resolve_checkpoint(name, options)
            for name, options in settings.get("checkpoints", {}).items()
        },
        providers={
            name: _resolve_provider(name, options)
            for name, options in settings.get("providers", {}).items()
        },
    )
