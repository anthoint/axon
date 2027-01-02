import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager

from ..core.errors import AxonError, AxonTimeoutError, as_axon_error, axon_errors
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


# Preserve cancellation and the original failure if provider cleanup also fails.
@asynccontextmanager
async def _closing_stream(source: AsyncGenerator[str, None]) -> AsyncIterator[None]:
    owner = asyncio.current_task()
    previous = owner.cancelling() if owner is not None else 0  # Ignore earlier cancellation requests.
    primary: asyncio.CancelledError | Exception | None = None
    try:
        async with aclosing(source):
            try:
                yield
            except (asyncio.CancelledError, Exception) as error:
                primary = error  # Save the failure before aclose() runs.
                raise
    except Exception as error:
        if isinstance(primary, asyncio.CancelledError):
            raise primary from as_axon_error(error, "Closing the text stream")

        # A provider interrupted during a read can fail in its own finally block.
        task = asyncio.current_task()
        baseline = previous if task is owner else 0
        if task is not None and task.cancelling() > baseline:
            cause = error.__context__
            cancelled = cause if isinstance(cause, asyncio.CancelledError) else asyncio.CancelledError()
            raise cancelled from as_axon_error(error, "Closing the text stream")

        if primary is not None and primary is not error:
            primary.add_note(f"Stream cleanup also failed ({type(error).__name__}).")
            raise primary  # Preserve its cause and retain the cleanup failure as context.
        raise  # A standalone cleanup failure is still an error.


# Apply separate deadlines to the first chunk, later chunks, and callbacks.
async def stream_text(source: AsyncGenerator[str, None], timeouts: StreamTimeoutConfig, *, on_chunk: Callable[[str], Awaitable[None]] | None = None) -> AsyncGenerator[str, None]:
    deadline: asyncio.Timeout | None = None  # Keep the last timer available through provider cleanup.
    try:
        timeout = timeouts.first_chunk_timeout  # Initial wait for visible text.
        async with _closing_stream(source):
            while True:
                # Only time the wait for text. The consumer controls when it asks for more.
                async with asyncio.timeout(timeout) as deadline:
                    chunk = await _next_text(source)

                if chunk is None:
                    return

                timeout = timeouts.idle_timeout  # Reset the deadline for each later chunk.
                yield chunk

                # Run the callback under its own deadline before requesting more text.
                if on_chunk is not None:
                    with axon_errors("Stream callback"):
                        async with asyncio.timeout(timeouts.checkpoint_wait_timeout) as deadline:
                            await on_chunk(chunk)
    except Exception as error:
        # A failing finally block or aclose() can replace the timer's original exception.
        if deadline is not None and deadline.expired() and not isinstance(error, (TimeoutError, AxonTimeoutError)):
            raise AxonTimeoutError("Text stream timed out and cleanup failed.") from error
        if isinstance(error, AxonError):
            raise  # Keep the provider's original SDK error.
        raise as_axon_error(error, "Text stream") from error
