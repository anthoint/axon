from dataclasses import dataclass, field
from typing import TypedDict

from ..core.validation import require_config_float, validate_config_bool, validate_config_int, validate_config_text, validate_config_type


# Control how a text provider selects tokens and limits reply length.
@dataclass(frozen=True, slots=True)
class GenerationConfig:
    temperature: float = 0.7  # Lower values favor more likely tokens.
    top_p: float = 0.9  # Cumulative probability threshold for sampling.
    top_k: int = 40  # Number of likely tokens to consider when sampling.
    max_new_tokens: int = 512  # Tokens reserved for each reply.
    repetition_penalty: float = 1.0  # Values above 1 discourage repeated tokens.
    do_sample: bool = True  # Use random sampling when enabled.

    # Validate sampling controls before loading a model or starting a request.
    def __post_init__(self) -> None:
        validate_config_bool(self.do_sample, "generation.do_sample")
        validate_config_int(self.max_new_tokens, "generation.max_new_tokens", minimum=1)
        validate_config_int(self.top_k, "generation.top_k", minimum=0)

        temperature = require_config_float(self.temperature, "generation.temperature", allow_zero=not self.do_sample)
        top_p = require_config_float(self.top_p, "generation.top_p", allow_zero=True, maximum=1.0)
        penalty = require_config_float(self.repetition_penalty, "generation.repetition_penalty")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "repetition_penalty", penalty)


# Describe how to locate a provider adapter and its dependency.
@dataclass(frozen=True, slots=True)
class ProviderConfig:
    module_path: str  # Python module containing the adapter.
    class_name: str  # Adapter class within that module.
    sdk: str  # Import name of the provider's SDK.

    # Require non-empty import and class names.
    def __post_init__(self) -> None:
        validate_config_text(self.module_path, "Provider module path")
        validate_config_text(self.class_name, "Provider class name")
        validate_config_text(self.sdk, "Provider SDK")


# Store connection details for an API-backed model.
@dataclass(frozen=True, slots=True)
class APIConfig:
    provider: str  # Name used to register the adapter.
    api_key: str | None = field(default=None, repr=False)  # Omit credentials from repr().
    base_url: str | None = None  # Optional endpoint override.

    # Require a provider name even when credentials are supplied elsewhere.
    def __post_init__(self) -> None:
        validate_config_text(self.provider, "API provider")


# Describe one model and how the manager should load it.
@dataclass(frozen=True, slots=True)
class ModelConfig:
    backend: str  # Name registered with the model manager.
    source: str = ""  # Local model path or remote model identifier.
    device: str = "auto"  # Choose CPU or CUDA at load time.
    dtype: str = "auto"  # Choose precision based on the device.
    context_length: int = 8192  # Token budget shared by the prompt and reply.
    load_on_startup: bool = True  # Load during create() instead of on first use.
    enabled: bool = True  # Allow the client to select this model.
    api: APIConfig | None = None  # Connection details for remote inference.

    # Validate the backend name, context length, and startup switches.
    def __post_init__(self) -> None:
        validate_config_text(self.backend, "Backend")
        validate_config_int(self.context_length, "model.context_length", minimum=1)
        validate_config_bool(self.load_on_startup, "model.load_on_startup")
        validate_config_bool(self.enabled, "model.enabled")
        if self.api is not None:
            validate_config_type(self.api, "model.api", APIConfig)


# Override only the generation settings that differ from the defaults.
class GenerationSettings(TypedDict, total=False):
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    repetition_penalty: float
    do_sample: bool


# Describe an adapter registration supplied by the application.
class ProviderSettings(TypedDict, total=False):
    module_path: str
    class_name: str
    sdk: str


# Accept a provider name and optional connection overrides.
class APISettings(TypedDict, total=False):
    provider: str
    api_key: str | None
    base_url: str | None


# Specify model settings before backend selection and validation.
class ModelSettings(TypedDict, total=False):
    backend: str
    source: str
    device: str
    dtype: str
    context_length: int
    load_on_startup: bool
    enabled: bool
    api: APISettings | None
