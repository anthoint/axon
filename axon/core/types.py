from typing import (Literal, TypedDict)
from enum import (StrEnum, auto)

# Supported conversation roles.
Role = Literal["system", "user", "assistant"]

# Shared message structure for local and API models.
class Message(TypedDict):
    role: Role
    content: str

# Shared generation states for local and API models.
class GenerationStatus(StrEnum):
    PENDING = auto()
    IN_PROGRESS = auto()
    STREAMING = auto()
    WAITING_FOR_CHECKPOINT = auto()
    RETRYING = auto()
    COMPLETED = auto()
    INCOMPLETE = auto()
    FAILED = auto()
    CANCELLED = auto()
    TIMED_OUT = auto()

# Results of checkpoint resolution.
class CheckpointStatus(StrEnum):
    ACCEPTED = auto()
    DUPLICATE = auto()
    CANCELLED = auto()
    FAILED = auto()