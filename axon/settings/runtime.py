from dataclasses import dataclass, field
from typing import TypedDict

from ..core.validation import validate_config_bool, validate_config_duration, validate_config_int, validate_config_type


# Set independent streaming deadlines in seconds.
@dataclass(frozen=True, slots=True)
class StreamTimeoutConfig:
    first_chunk_timeout: float = 60.0  # Time to the first nonempty chunk.
    idle_timeout: float = 5.0  # Wait for each subsequent chunk.
    checkpoint_wait_timeout: float = 60.0  # Time allowed for each chunk callback.

    # Check every deadline before the stream can emit its first chunk.
    def __post_init__(self) -> None:
        validate_config_duration(self.first_chunk_timeout, "stream.first_chunk_timeout")
        validate_config_duration(self.idle_timeout, "stream.idle_timeout")
        validate_config_duration(self.checkpoint_wait_timeout, "stream.checkpoint_wait_timeout")


# Control model loading, requests, and stream behavior.
@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    max_workers: int = 4  # Maximum concurrent model loads.
    request_timeout: float = 60.0  # Seconds allowed for one non-streaming request.
    enable_streaming: bool = True  # Allow calls to stream().
    enable_interruption: bool = True  # Reserved for input-driven interruption.

    text_stream: StreamTimeoutConfig = field(default_factory=StreamTimeoutConfig)  # Text generation deadlines.
    audio_stream: StreamTimeoutConfig = field(default_factory=StreamTimeoutConfig)  # Reserved for audio.

    # Validate the worker limit, request timeout, and runtime switches.
    def __post_init__(self) -> None:
        validate_config_int(self.max_workers, "runtime.max_workers", minimum=1)
        validate_config_duration(self.request_timeout, "runtime.request_timeout")
        validate_config_bool(self.enable_streaming, "runtime.enable_streaming")
        validate_config_bool(self.enable_interruption, "runtime.enable_interruption")
        validate_config_type(self.text_stream, "runtime.text_stream", StreamTimeoutConfig)
        validate_config_type(self.audio_stream, "runtime.audio_stream", StreamTimeoutConfig)


# Set console and file logging preferences for the application.
@dataclass(frozen=True, slots=True)
class LoggingConfig:
    enabled: bool = True  # Master logging switch.
    level: str = "INFO"  # Minimum severity to report.
    console: bool = True  # Show startup information in the terminal.
    file: bool = False  # Request file logging.
    max_size_mb: int = 10  # Size limit per log file in megabytes.
    backup_count: int = 5  # Number of rotated files to retain.

    # Validate each logging switch independently.
    def __post_init__(self) -> None:
        validate_config_bool(self.enabled, "logging.enabled")
        validate_config_bool(self.console, "logging.console")
        validate_config_bool(self.file, "logging.file")


# Set the retry and fallback policy for one checkpoint.
@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    timeout: float = 10.0  # Seconds allowed for each attempt.
    retries: int = 0  # Extra attempts after a timeout or connection error.
    retry_delay: float = 1.0  # Seconds to wait between attempts.
    allow_fallback: bool = False  # Allow a supplied fallback after retries run out.

    # Allow immediate retries while keeping each attempt's timeout positive.
    def __post_init__(self) -> None:
        validate_config_duration(self.timeout, "checkpoint.timeout")
        validate_config_int(self.retries, "checkpoint.retries", minimum=0)
        validate_config_duration(self.retry_delay, "checkpoint.retry_delay", allow_zero=True)
        validate_config_bool(self.allow_fallback, "checkpoint.allow_fallback")


# Override individual deadlines for a text or audio stream.
class StreamTimeoutSettings(TypedDict, total=False):
    first_chunk_timeout: float
    idle_timeout: float
    checkpoint_wait_timeout: float


# Accept runtime overrides and nested stream settings.
class RuntimeSettings(TypedDict, total=False):
    max_workers: int
    request_timeout: float
    enable_streaming: bool
    enable_interruption: bool
    text_stream: StreamTimeoutSettings
    audio_stream: StreamTimeoutSettings


# Override logging preferences independently of runtime settings.
class LoggingSettings(TypedDict, total=False):
    enabled: bool
    level: str
    console: bool
    file: bool
    max_size_mb: int
    backup_count: int


# Override a named checkpoint's limits without replacing other policies.
class CheckpointSettings(TypedDict, total=False):
    timeout: float
    retries: int
    retry_delay: float
    allow_fallback: bool
