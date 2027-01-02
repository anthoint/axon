import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import get_args

from .core.errors import AxonError, ValidationError
from .core.types import Message, Role
from .core.validation import require_text


# Keep message history and turn ordering local to one conversation.
class Conversation:
    # Start an empty session with its own lock.
    def __init__(self) -> None:
        self._messages: list[Message] = []  # Saved messages in conversation order.
        self._turn_lock = asyncio.Lock()  # Only one turn can use this session at a time.
        self._revision = 0  # Changes whenever history is edited.

    # Validate an externally supplied message before adding it to the session.
    def add_message(self, role: Role, content: str) -> None:
        if role not in get_args(Role):
            raise ValidationError("Invalid conversation role.")
        require_text(content, "Message must be a non-empty string.")

        self._messages.append({"role": role, "content": content})
        self._revision += 1

    # Copy each message so callers cannot edit the saved history.
    def get_messages(self) -> list[Message]:
        return [message.copy() for message in self._messages]

    # Discard history and invalidate any reply still being generated.
    def clear(self) -> None:
        self._messages.clear()
        self._revision += 1

    # Hold the session lock until the turn finishes.
    @asynccontextmanager
    async def turn(self) -> AsyncIterator[int]:
        async with self._turn_lock:
            yield self._revision

    # Save the user message and reply together.
    def commit_turn(self, revision: int, text: str, reply: str) -> None:
        # Reject a stale reply if another operation changed the history.
        if revision != self._revision:
            raise AxonError("Conversation changed during generation.")

        require_text(text, "Message must be a non-empty string.")
        require_text(reply, "Cannot save an empty reply.")

        self._messages.extend([
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply}
        ])
        self._revision += 1
