import asyncio
from collections.abc import Awaitable, Callable

from .checkpoints import Checkpoints
from .types import CheckpointStatus
from .validation import require_key
from ..config import CheckpointConfig


# Retry an operation only after a timeout or connection failure.
async def _run_with_retries[T](
    operation: Callable[[], Awaitable[T]],
    policy: CheckpointConfig,
    *,
    use_policy_timeout: bool = True,
    fallback: Callable[[], Awaitable[T]] | None = None
) -> T:
    remaining = policy.retries  # Extra attempts after the first failure.
    timeout = policy.timeout if use_policy_timeout else None  # Streams manage their own deadlines.

    while True:
        try:
            # Start a fresh deadline for every attempt.
            async with asyncio.timeout(timeout):
                return await operation()
        except (TimeoutError, ConnectionError):
            # Only use a fallback after the last attempt fails.
            if remaining <= 0:
                if not policy.allow_fallback or fallback is None:
                    raise  # Preserve the last timeout or connection error.

                # The fallback gets its own deadline, even when the operation handles timeouts.
                async with asyncio.timeout(policy.timeout):
                    return await fallback()

            remaining -= 1
            await asyncio.sleep(policy.retry_delay)


# Coordinate checkpoint execution for a single request.
class Coordinator:
    # Keep the request's policies and results separate from other requests.
    def __init__(self, policies: dict[str, CheckpointConfig]) -> None:
        self._policies = policies.copy()  # Snapshot of the caller's policies.
        self.checkpoints = Checkpoints(set(policies))  # One result per policy.
        self._started: set[str] = set()  # Claimed before the first await.

    # Start an operation once and publish its outcome to the checkpoint.
    async def execute(
        self,
        name: str,
        operation: Callable[[], Awaitable[object]],
        *,
        use_policy_timeout: bool = True,
        fallback: Callable[[], Awaitable[object]] | None = None
    ) -> CheckpointStatus:
        policy = require_key(self._policies, name, "checkpoint")  # Policy for this operation.

        # Concurrent callers can wait for the first caller's result.
        if name in self._started:
            return CheckpointStatus.DUPLICATE

        self._started.add(name)

        try:
            result = await _run_with_retries(
                operation,
                policy,
                fallback=fallback,
                use_policy_timeout=use_policy_timeout
            )
        except asyncio.CancelledError:
            self.checkpoints.cancel(name)
            raise  # Propagate cancellation to the caller.
        except Exception as error:
            return self.checkpoints.fail(name, error)

        return self.checkpoints.complete(name, result)

    # Join an existing operation or start it, then return its checkpoint result.
    async def run(
        self,
        name: str,
        operation: Callable[[], Awaitable[object]],
        *,
        use_policy_timeout: bool = True,
        fallback: Callable[[], Awaitable[object]] | None = None
    ) -> object:
        await self.execute(name, operation, fallback=fallback, use_policy_timeout=use_policy_timeout)
        result = await self.checkpoints.wait_for(name)  # Results keyed by checkpoint name.
        return result[name]
