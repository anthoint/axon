from pathlib import Path
from typing import TypedDict
from dataclasses import (dataclass, field)


@dataclass(frozen=True, slots=True)
class InstanceConfig:
    instance_id: str # Unique instance identifier 
    name: str # Display name
    directory: Path # Root instance directory

    _model_path: Path | None = None
    _memory_path: Path | None = None
    _log_path: Path | None = None
    _voice_path: Path | None = None

    @property
    def model_path(self) -> Path:
        return self._model_path or self.directory / "weights"

    @property
    def memory_path(self) -> Path:
        return self._memory_path or self.directory / "memory"

    @property
    def log_path(self) -> Path:
        return self._log_path or self.directory / "logs"

    @property
    def voice_path(self) -> Path:
        return self._voice_path or self.directory / "voice"

# Model configuration
@dataclass(frozen=True, slots=True)
class ModelConfig:
    backend: str = "pytorch" # Framework used for model'
    source: str = "" # Local path or remote model identifier
    device: str = "auto" # Compute device (auto, cpu, inference)
    dtype: str = "auto" # Numerical precision (float32, float16, bfloat16)
    context_length: int = 8192 # Maximum tokens in the context window
    load_on_startup: bool = True # Initialize during startup
    enabled: bool = True # Enable or disable model

# Generation configuration
@dataclass(frozen=True, slots=True)
class GenerationConfig:
    temperature: float = 0.7 # Controls randomness during generation
    top_p: float = 0.9 # Samples from tokens covering this cumulative probability
    top_k: int = 40 # Limits sampling to the K most probable tokens 
    max_new_tokens: int = 512 # Maximum number of tokens generated per response
    repetition_penalty: float = 1.0 # Discourages repeated tokens when above 1.0
    do_sample: bool = True # Enables randomized token sampling

# Independent timeout settings for each streaming modality.
@dataclass(frozen=True, slots=True)
class StreamTimeoutConfig:
    first_chunk_timeout: float = 60.0 # Maximum wait for inital input
    idle_timeout: float = 5.0 # Maximum wait between chunks
    checkpoint_wait_timeout: float = 60.0 # Maximum checkpoint wait

# Runtime configuration
@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    max_workers: int = 4 # Maximum concurrent background workers
    request_timeout: float = 60.0 # Maximum request duration in seconds
    enable_streaming: bool = True # Streams output as tokens are generated
    enable_interruption: bool = True # Allows new input to interrupt generation

    # Independent streaming configurations.
    text_stream: StreamTimeoutConfig = field(default_factory=StreamTimeoutConfig)
    audio_stream: StreamTimeoutConfig = field(default_factory=StreamTimeoutConfig)

# Logging configuration
@dataclass(frozen=True, slots=True)
class LoggingConfig:
    enabled: bool = True # Enables runtime logging
    level: str = "INFO" # Minimum severity level to record
    console: bool = True # Displays logs in the terminal
    file: bool = False # Saves logs to disk
    max_size_mb: int = 10 # Maximum size of each log file
    backup_count: int = 5 # Number of rotated log files retained

# Checkpoint configuration
@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    timeout: float = 10.0 # Maximum duration per attempt in seconds
    retries: int = 0 # Additional attempts after failure
    retry_delay: float = 1.0 # Delay between attempts in seconds
    allow_fallback: bool = False # Permit an alternative result

# Master configuration
@dataclass(frozen=True, slots=True)
class Config: 
    instance: InstanceConfig
    models: dict[str, ModelConfig] = field(default_factory=dict)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoints: dict[str, CheckpointConfig] = field(default_factory=dict)

    # Populate missing checkpoint policies while preserving custom settings
    def __post_init__(self) -> None:
        defaults = {
            "model": CheckpointConfig(timeout=45.0),
            "context": CheckpointConfig(timeout=5.0),
            "generation": CheckpointConfig(timeout=60.0),
        }

        object.__setattr__(self, "checkpoints", defaults | self.checkpoints)

# Optional generation overrides
class GenerationSettings(TypedDict, total=False):
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    repetition_penalty: float
    do_sample: bool

# Structured debug events
class DebugEvent(TypedDict):
    timestamp: float # Unix timestamp
    instance_id: str # Originating AI instance
    subsystem: str # Component producing the event
    level: str # Logging severity
    message: str # Human-readable description
    metadata: dict # Additional diagnostic information

config = Config(
    instance=InstanceConfig(
        instance_id="default",
        name="default",
        directory=Path(__file__).resolve().parents[1] / "instances" / "default",
    ),
    models={
        "conversation": ModelConfig(
            backend="pytorch",
            source="conversation",
            device="auto",
            dtype="auto",
        ),
    },
)