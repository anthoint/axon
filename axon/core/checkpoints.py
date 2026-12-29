import asyncio

from typing import Literal
from collections.abc import Callable

from .validation import require_key

CompletionStatus = Literal["accepted", "duplicate", "cancelled", "failed"]

class Checkpoints:
    def __init__(self, names: set[str]) -> None:
        # Retrieve the active event loop
        loop = asyncio.get_running_loop()

        # Create independent checkpoints for each subsystem
        self._results: dict[str, asyncio.Future[object]] = {
            name: loop.create_future() for name in names
        }

    def _resolve(self, name: str, publish: Callable[[asyncio.Future[object]], object]) -> CompletionStatus:
        future = require_key(self._results, name, "checkpoint")
        
        # Classify existing checkpoint state
        if future.cancelled():
            return "cancelled"

        elif future.done():
            return "failed" if future.exception() is not None else "duplicate"

        else:
            publish(future)
            return "accepted"
        
    def complete(self, name: str, result: object) -> CompletionStatus:
        return self._resolve(name, lambda future: future.set_result(result))

    def fail(self, name: str, error: Exception) -> CompletionStatus:
        return self._resolve(name, lambda future: future.set_exception(error))

    def cancel(self, name: str) -> CompletionStatus:
        return self._resolve(name, lambda future: future.cancel())
    
    async def wait_for(self, *names: str, timeout: float | None = None) -> dict[str, object]:
        # Retrieve required checkpoints
        futures = [require_key(self._results, name, "checkpoint") for name in names]

        # Wait for required results
        async with asyncio.timeout(timeout):
            values = await asyncio.gather(*(asyncio.shield(future) for future in futures))

        return dict(zip(names, values))
