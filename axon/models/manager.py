import asyncio
from typing import Any

from ..config import Config
from ..core.errors import AxonError, ConfigurationError, MissingConfigurationError, axon_errors
from ..core.lifecycle import wait_for_result
from ..core.validation import validate_config_text
from .base import ModelBackend


# Manage backend registration, shared model loads, and resource cleanup.
class ModelManager:
    # Keep the model cache and concurrency limits local to this client.
    def __init__(self, config: Config) -> None:
        self.config = config  # Resolved once by the Axon client.
        self._models: dict[str, object] = {}  # Loaded resources by model name.
        self._locks: dict[str, asyncio.Lock] = {}  # One lock per model.
        self._pending: dict[str, asyncio.Task[object]] = {}  # Loads shared by concurrent callers.
        self._shutdown_lock = asyncio.Lock()  # Guards the full unload sequence.
        self._semaphore = asyncio.Semaphore(config.runtime.max_workers)  # Shared load limit.
        self._backends: dict[str, ModelBackend[Any]] = {}  # Registered backend instances.

    # Register a backend under the name used in model settings.
    def register_backend(self, name: str, backend: ModelBackend[Any]) -> None:
        validate_config_text(name, "Backend name")
        if name in self._backends:
            raise ConfigurationError(f"Backend '{name}' is already registered.")

        self._backends[name] = backend

    # Look up the backend selected by a model's configuration.
    def _get_backend(self, name: str) -> ModelBackend[Any]:
        backend = self._backends.get(name)

        if backend is None:
            raise MissingConfigurationError(f"Backend '{name}' is not registered.")

        return backend

    # Share one load per model even when a caller stops waiting.
    async def load(self, name: str) -> object:
        if self._shutdown_lock.locked():
            raise AxonError("Model manager is shutting down.")

        task = self._pending.get(name)  # Reuse an in-flight task when possible.

        # Only the first caller starts a load and installs its cleanup callback.
        if task is None:
            task = asyncio.create_task(self._load(name))
            self._pending[name] = task

            # Remove the completed task so a later request can retry a failed load.
            def finished(done: asyncio.Task[object]) -> None:
                self._pending.pop(name, None)

                if not done.cancelled():
                    done.exception()  # Retrieve failures even if all callers left.

            task.add_done_callback(finished)

        return await wait_for_result(task)  # Keep the shared load alive.

    # Load a model once and cache the resource returned by its backend.
    async def _load(self, name: str) -> object:
        settings = self.config.models.get(name)

        if settings is None:
            raise MissingConfigurationError(f"Unknown model: {name}.")

        if not settings.enabled:
            raise AxonError(f"Model is disabled: {name}.")

        lock = self._locks.setdefault(name, asyncio.Lock())  # Shared with unload().

        # Check the cache inside the lock in case another caller finished first.
        async with lock:
            model = self._models.get(name)

            if model is not None:
                return model

            backend = self._get_backend(settings.backend)  # Adapter for this model.

            # Limit simultaneous backend loads across different models.
            async with self._semaphore:
                with axon_errors(f"Loading model '{name}'"):
                    model = await backend.load(settings)

            self._models[name] = model

            return model

    # Return a cached model without starting a load.
    def get_model(self, name: str) -> object:
        model = self._models.get(name)

        if model is None:
            raise AxonError(f"Model '{name}' is not loaded.")

        return model

    # Load enabled startup models concurrently.
    async def load_all(self) -> None:
        tasks = [
            self.load(name)
            for name, settings in self.config.models.items()
            if settings.enabled and settings.load_on_startup
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # All loads have finished, so it is safe to report the first failure.
        for result in results:
            if isinstance(result, BaseException):
                raise result

    # Release one model through the backend that loaded it.
    async def unload(self, name: str) -> None:
        pending = self._pending.get(name)

        # A scheduled load may still be waiting to create its lock.
        if pending is not None:
            await asyncio.wait([pending])

        lock = self._locks.get(name)

        if lock is None:
            return

        # Use the same lock as loading so the resource stays valid during cleanup.
        async with lock:
            model = self._models.get(name)

            if model is None:
                return

            settings = self.config.models[name]
            backend = self._get_backend(settings.backend)

            with axon_errors(f"Unloading model '{name}'"):
                await backend.unload(model)
            self._models.pop(name, None)  # Drop the reference after cleanup succeeds.

    # Finish pending loads before releasing all cached models.
    async def unload_all(self) -> None:
        """self._locks contains the per-model locks created by load()."""

        # Block new loads throughout the shutdown sequence.
        async with self._shutdown_lock:
            pending = tuple(self._pending.values())  # Snapshot before callbacks remove tasks.

            if pending:
                await asyncio.wait(pending)

            names = list(self._locks)
            results = await asyncio.gather(*(self.unload(name) for name in names), return_exceptions=True)

            # Report a cleanup failure after every backend has had a chance to finish.
            for result in results:
                if isinstance(result, BaseException):
                    raise result
