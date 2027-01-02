from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from ..core.validation import require_config_path


# Group an instance's identity and storage locations.
@dataclass(frozen=True, slots=True)
class InstanceConfig:
    directory: Path  # Instance root for relative storage paths.
    name: str = "default"  # Display name shown at startup.
    instance_id: str = field(default_factory=lambda: str(uuid4()), init=False)  # Unique to this instance.

    _model_path: Path | None = None  # Optional weights directory.
    _memory_path: Path | None = None  # Optional memory directory.
    _log_path: Path | None = None  # Optional log directory.
    _voice_path: Path | None = None  # Optional voice directory.

    # Normalize direct inputs without rebasing paths already resolved by resolve_config().
    def __post_init__(self) -> None:
        object.__setattr__(self, "directory", require_config_path(self.directory, "instance.directory"))

        for key in ("model_path", "memory_path", "log_path", "voice_path"):
            value = getattr(self, f"_{key}")
            if value is not None:
                object.__setattr__(self, f"_{key}", require_config_path(value, f"instance.{key}"))

    # Use the instance's weights folder unless the caller chose another path.
    @property
    def model_path(self) -> Path:
        return self._model_path or self.directory / "weights"

    # Resolve the directory reserved for persistent memory.
    @property
    def memory_path(self) -> Path:
        return self._memory_path or self.directory / "memory"

    # Resolve the directory reserved for diagnostic logs.
    @property
    def log_path(self) -> Path:
        return self._log_path or self.directory / "logs"

    # Resolve the directory for voice assets.
    @property
    def voice_path(self) -> Path:
        return self._voice_path or self.directory / "voice"


# Accept strings or paths for optional storage overrides.
class InstanceSettings(TypedDict, total=False):
    name: str
    directory: str | Path
    model_path: str | Path
    memory_path: str | Path
    log_path: str | Path
    voice_path: str | Path
