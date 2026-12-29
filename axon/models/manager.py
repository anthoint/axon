import asyncio

from ..config import Config

from .backends.base import ModelBackend

class ModelManager:
    def __init__(self, config: Config) -> None:
        self.config = config
        self._models: dict[str, object] = {}
        self._locks: dict[str, asyncio.Lock] = {}

        # Track active model loading tasks.
        self._pending: dict[str, asyncio.Task[object]] = {}

        # Prevents new loading operations during shutdown
        self._shutdown_lock = asyncio.Lock()

        # Limits how many operations can enter a section simultaneously
        self._semaphore = asyncio.Semaphore(config.runtime.max_workers)

        self._backends: dict[str, ModelBackend] = {}

    # Share one loading task per model and protect it from caller cancellation.
    async def load(self, name: str) -> object:
        if self._shutdown_lock.locked():
            raise RuntimeError("Model manager is shutting down.")

        task = self._pending.get(name)

        if task is None:
            task = asyncio.create_task(self._load(name))
            self._pending[name] = task

            # Remove the completed task from the pending loads.
            def finished(done: asyncio.Task[object]) -> None:
                self._pending.pop(name, None)

                if not done.cancelled():
                    done.exception()  # Retrieve failures if no caller remains.

            task.add_done_callback(finished)

        return await asyncio.shield(task)

    # Load and cache one model under its existing lock.
    async def _load(self, name: str) -> object:
        # Retrieve model configuration
        settings = self.config.models.get(name)

        if settings is None:
            raise KeyError(f"Unknown model: {name}.")

        if not settings.enabled:
            raise RuntimeError(f"Model is disabled: {name}.")

        # Create or retrieve the model's lock
        lock = self._locks.setdefault(name, asyncio.Lock())

        async with lock:
            # Return the cached model if available.
            model = self._models.get(name)

            if model is not None:
                return model

            # Retrieve registered backend
            backend = self._backends.get(settings.backend)

            if backend is None:
                raise ValueError(f"Backend '{settings.backend}' is not registered.")

            # Limit concurrent model loading
            async with self._semaphore:
                model = await backend.load(settings)

            self._models[name] = model

            return model

    def get_model(self, name: str ) -> object:
        model = self._models.get(name)

        if model is None: 
            raise RuntimeError(f"Model '{name}' is not loaded.")

        return model

    async def load_all(self) -> None:
        # Collect enabled startup models
        tasks = [
            self.load(name)
            for name, settings in self.config.models.items()
            if settings.enabled and settings.load_on_startup
        ]

        # Wait for all loading operations to finish
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Propagate loading failures
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def unload(self, name: str) -> None:
        # Retrieve the existing model lock
        lock = self._locks.get(name)

        if lock is None:
            return

        async with lock:
            model = self._models.get(name)

            if model is None:
                return

            settings = self.config.models[name]
            backend = self._backends[settings.backend]

            # Perform backend-specific cleanup 
            await backend.unload(model)

            # Release manager's reference
            self._models.pop(name, None)

    async def unload_all(self) -> None:
        """self._locks contains the per-model locks created by load()."""
        async with self._shutdown_lock:
            # Wait for active workers before unloading models
            pending = tuple(self._pending.values())

            if pending:
                await asyncio.wait(pending)

            names = list(self._locks)

            results = await asyncio.gather(*(self.unload(name) for name in names), return_exceptions=True)

            for result in results:
                if isinstance(result, BaseException):
                    raise result
                
    def register_backend(self, name: str, backend: ModelBackend) -> None:
        # Prevent duplicate backend registrations
        if name in self._backends:
            raise ValueError(f"Backend '{name}' is already registered.")

        self._backends[name] = backend
