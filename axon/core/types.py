from dataclasses import dataclass
from typing import Literal, TypedDict
from enum import StrEnum, auto


Role = Literal["system", "user", "assistant"]  # Accepted conversation roles.


# Use the same message shape across providers.
class Message(TypedDict):
    role: Role  # Who supplied this message.
    content: str  # Text passed to the provider.


# Carry temporary instructions separately from the client's settings.
@dataclass(frozen=True, slots=True, kw_only=True)
class RequestContext:
    instructions: str  # System instructions for this request only.


# Describe generation progress independently of the backend.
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


# Report what happened when a caller tried to resolve a checkpoint.
class CheckpointStatus(StrEnum):
    ACCEPTED = auto()
    DUPLICATE = auto()  # Another call already claimed this checkpoint.
    CANCELLED = auto()
    FAILED = auto()
