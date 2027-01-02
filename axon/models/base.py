from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from typing import Protocol

from ..core.types import Message
from ..settings.models import GenerationConfig, ModelConfig


# Define how a backend acquires and releases a model resource.
class ModelBackend[T](Protocol):
    # Build a resource from one model's resolved settings.
    async def load(self, settings: ModelConfig) -> T:
        ...

    # Release the resource returned by load().
    async def unload(self, model: T) -> None:
        ...


# Define the text operations a loaded model can provide.
class TextProvider(Protocol):
    # Return a complete reply for the supplied messages.
    async def generate(self, messages: Sequence[Message], settings: GenerationConfig) -> str:
        ...

    # Yield reply chunks as the provider produces them.
    def stream(self, messages: Sequence[Message], settings: GenerationConfig) -> AsyncGenerator[str, None]:
        ...


# Extend text generation with access to developer-defined tools.
class ToolProvider(TextProvider, Protocol):
    # Request a permitted tool through the callback for this turn.
    async def generate_with_tools(
        self,
        messages: Sequence[Message],
        settings: GenerationConfig,
        *,
        tools: frozenset[str],
        invoke: Callable[[str, dict[str, object]], Awaitable[object]]
    ) -> str:
        ...
