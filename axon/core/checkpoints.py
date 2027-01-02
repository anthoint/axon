import asyncio
from collections.abc import Callable

from .errors import as_axon_error, axon_errors
from .lifecycle import wait_for_result
from .types import CheckpointStatus
from .validation import require_key


# Share the outcome of each named operation within one request.
class Checkpoints:
    # Create a separate future for each checkpoint.
    @axon_errors("Checkpoint initialization")
    def __init__(self, names: set[str]) -> None:
        loop = asyncio.get_running_loop()  # Bind the futures to the caller's event loop.
        self._results: dict[str, asyncio.Future[object]] = {name: loop.create_future() for name in names}

    # Publish only the first outcome and report the state to later callers.
    def _resolve(self, name: str, publish: Callable[[asyncio.Future[object]], object]) -> CheckpointStatus:
        future = require_key(self._results, name, "checkpoint")  # The shared result for this name.

        # Check cancellation first because cancelled futures also count as done.
        if future.cancelled():
            return CheckpointStatus.CANCELLED
        elif future.done():
            return CheckpointStatus.FAILED if future.exception() is not None else CheckpointStatus.DUPLICATE
        else:
            publish(future)
            return CheckpointStatus.ACCEPTED

    # Deliver a result to everyone waiting on this checkpoint.
    def complete(self, name: str, result: object) -> CheckpointStatus:
        return self._resolve(name, lambda future: future.set_result(result))

    # Share one Axon error with every current and future waiter.
    def fail(self, name: str, error: Exception) -> CheckpointStatus:
        def publish(future: asyncio.Future[object]) -> None:
            future.set_exception(as_axon_error(error, f"Checkpoint '{name}'"))
            future.exception()  # A failed checkpoint may never have a waiter.

        return self._resolve(name, publish)

    # Cancel a pending checkpoint and wake its waiters.
    def cancel(self, name: str) -> CheckpointStatus:
        return self._resolve(name, lambda future: future.cancel())

    # Wait only for the named checkpoints and return results by name.
    async def wait_for(self, *names: str, timeout: float | None = None) -> dict[str, object]:
        with axon_errors("Checkpoint wait"):
            futures = [require_key(self._results, name, "checkpoint") for name in names]

            # Timing out this waiter must leave the shared futures available to others.
            async with asyncio.timeout(timeout):
                if len(futures) == 1:
                    return {names[0]: await wait_for_result(futures[0])}
                values = await asyncio.gather(*(wait_for_result(future) for future in futures))

        return dict(zip(names, values))
