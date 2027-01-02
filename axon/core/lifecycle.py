import asyncio
from typing import Any
from contextlib import contextmanager
from collections.abc import Iterator

from .errors import AxonError


# Track client requests and workers through shutdown.
class Lifecycle:
    # Start accepting work with no requests in flight.
    def __init__(self) -> None:
        self._closing = False  # Stays set after shutdown starts.
        self._active: set[asyncio.Future[Any]] = set()  # Request futures and worker tasks.

    # Reject new work as soon as shutdown begins.
    def ensure_open(self) -> None:
        if self._closing:
            raise AxonError("Axon is shutting down or has shut down.")

    # Keep the request active until its context exits, including on errors.
    @contextmanager
    def request(self) -> Iterator[None]:
        self.ensure_open()

        done = asyncio.get_running_loop().create_future()  # Signals that this request has exited.
        self._active.add(done)

        try:
            yield
        finally:
            self._active.remove(done)
            done.set_result(None)

    # Keep a worker visible to shutdown even if its caller stops waiting.
    def track[T](self, task: asyncio.Task[T]) -> asyncio.Task[T]:
        self._active.add(task)
        task.add_done_callback(self._active.discard)
        return task

    # Stop accepting requests and wait for all outstanding work.
    async def drain(self) -> None:
        self._closing = True

        # An accepted request can start another worker while shutdown waits.
        while self._active:
            await asyncio.wait(self._active)
