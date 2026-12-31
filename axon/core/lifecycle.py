import asyncio

from typing import Any
from contextlib import contextmanager
from collections.abc import Iterator

from .errors import AxonError


class Lifecycle:
    def __init__(self) -> None:
        self._closing = False # Block new requests during shutdown.
        self._active: set[asyncio.Future[Any]] = set() # Active requests and workers.

    # Reject new work before it can load a model.
    def ensure_open(self) -> None:
        if self._closing:
            raise AxonError("Axon is shutting down or has shut down.")

    # Track a request until it finishes or hands off to a worker.
    @contextmanager
    def request(self) -> Iterator[None]:
        self.ensure_open()

        done = asyncio.get_running_loop().create_future()
        self._active.add(done)

        try:
            yield
        finally:
            self._active.remove(done)
            done.set_result(None)

    # Track a worker belonging to an accepted request.
    def track[T](self, task: asyncio.Task[T]) -> asyncio.Task[T]:
        self._active.add(task)
        task.add_done_callback(self._active.discard)
        return task

    # Wait for all active requests and workers to finish.
    async def drain(self) -> None:
        self._closing = True

        while self._active:
            await asyncio.wait(self._active)

