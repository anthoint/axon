import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing

from ..core.errors import AxonError
from ..settings.runtime import StreamTimeoutConfig


# Skip empty events while preserving spaces and newlines in generated text.
async def _next_text(source: AsyncGenerator[str, None]) -> str | None:
    async for chunk in source:
        if not isinstance(chunk, str):
            raise AxonError("Provider returned an invalid text chunk.")

        if chunk:
            return chunk

        await asyncio.sleep(0)  # Let cancellation and timers run between empty events.

    return None


# Apply separate deadlines to the first chunk, later chunks, and callbacks.
async def stream_text(
    source: AsyncGenerator[str, None],
    timeouts: StreamTimeoutConfig,
    *,
    on_chunk: Callable[[str], Awaitable[None]] | None = None
) -> AsyncGenerator[str, None]:
    timeout = timeouts.first_chunk_timeout  # Initial wait for visible text.

    # Close the provider's generator on completion, cancellation, or early exit.
    async with aclosing(source):
        while True:
            # Only time the wait for text. The consumer controls when it asks for more.
            async with asyncio.timeout(timeout):
                chunk = await _next_text(source)

            if chunk is None:
                return

            timeout = timeouts.idle_timeout  # Reset the deadline for each later chunk.
            yield chunk

            # Run the callback under its own deadline before requesting more text.
            if on_chunk is not None:
                async with asyncio.timeout(timeouts.checkpoint_wait_timeout):
                    await on_chunk(chunk)
