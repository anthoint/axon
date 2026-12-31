import asyncio

from collections.abc import (Awaitable, Callable)

from .checkpoints import Checkpoints
from .types import CheckpointStatus
from .validation import require_key

from ..config import CheckpointConfig


async def _run_with_retries[T](operation: Callable[[], Awaitable[T]], policy: CheckpointConfig, *, use_policy_timeout: bool = True, fallback: Callable[[], Awaitable[T]] | None = None) -> T:
    remaining = policy.retries

    # Allow operations to manage their own timeouts.
    timeout = policy.timeout if use_policy_timeout else None

    while True:
        try:
            # Execute within the configured time limit.
            async with asyncio.timeout(timeout):
                return await operation()

        except (TimeoutError, ConnectionError):
            # Handle the failure when retries are exhausted.
            if remaining <= 0:
                if not policy.allow_fallback or fallback is None:
                    raise # Re-raise the original TimeoutError or ConnectionError.

                # Attempt the fallback operation.
                async with asyncio.timeout(policy.timeout):
                    return await fallback()

            remaining -= 1

            # Wait before attempting again.
            await asyncio.sleep(policy.retry_delay)

class Coordinator:
    def __init__(self, policies: dict[str, CheckpointConfig]) -> None:
        # Independent request configuration.
        self._policies = policies.copy()

        # Initialize request checkpoints.
        self.checkpoints = Checkpoints(set(policies))

        # Track operations already initiated.
        self._started: set[str] = set()

    async def execute(self, name: str, operation: Callable[[], Awaitable[object]], *, use_policy_timeout: bool = True, fallback: Callable[[], Awaitable[object]] | None = None) -> CheckpointStatus:
        # Retrieve the subsystem's execution policy.
        policy = require_key(self._policies, name, "checkpoint")

        # Prevent duplicate execution.
        if name in self._started:
            return CheckpointStatus.DUPLICATE

        self._started.add(name)

        try:
            result = await _run_with_retries(operation, policy, fallback=fallback, use_policy_timeout=use_policy_timeout)

        except asyncio.CancelledError:
            self.checkpoints.cancel(name)
            raise # Re-raise asyncio.CancelledError.

        except Exception as error:
            return self.checkpoints.fail(name, error)

        return self.checkpoints.complete(name, result)

    async def run(self, name: str, operation: Callable[[], Awaitable[object]], *, use_policy_timeout: bool = True, fallback: Callable[[], Awaitable[object]] | None = None) -> object:
        # Execute the subsystem.
        await self.execute(name, operation, fallback=fallback, use_policy_timeout=use_policy_timeout)

        # Retrieve its checkpoint result.
        result = await self.checkpoints.wait_for(name)
        return result[name]
