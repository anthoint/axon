import asyncio

from contextlib import asynccontextmanager

from collections.abc import AsyncIterator

from .core.errors import AxonError
from .core.types import (Message, Role)
from .core.validation import (validate_message, validate_chat_message, validate_reply)

class Conversation:
    def __init__(self) -> None:
        self._messages: list[Message] = []
        self._turn_lock = asyncio.Lock()
        self._revision = 0

    # Validate the role and content before updating conversation history.
    def add_message(self, role: Role, content: str) -> None:

        message: Message = {"role": role, "content": content}

        validate_chat_message(message)

        self._messages.append(message)
        self._revision += 1

    def get_messages(self) -> list[Message]:
        # Return an independent copy of the conversation history.
        return [message.copy() for message in self._messages]

    def clear(self) -> None:
        # Remove all messages from the current session.
        self._messages.clear()

        self._revision += 1

    @asynccontextmanager
    async def turn(self) -> AsyncIterator[int]:
        # Allow one active turn per conversation.
        async with self._turn_lock:
            yield self._revision

    def commit_turn(self, revision: int, text: str, reply: str) -> None:
        # Reject outdated conversation results.

        if revision != self._revision:
            raise AxonError("Conversation changed during generation.")

        validate_message(text)
        validate_reply(reply)

        # Commit both messages together.
        self._messages.extend([
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply}
        ])

        self._revision += 1