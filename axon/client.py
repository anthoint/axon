import asyncio
from inspect import CORO_CREATED, getcoroutinestate, isawaitable, iscoroutine, iscoroutinefunction
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import replace
from typing import cast

from .config import Config, ConfigSettings, resolve_config
from .context import trim_history
from .conversation import Conversation
from .core.coordinator import Coordinator
from .core.capabilities import CapabilityRegistry
from .core.errors import AxonError, ConfigurationError, MissingConfigurationError, ValidationError, axon_errors
from .core.lifecycle import Lifecycle, observe_failure, wait_for_result
from .core.types import Message, RequestContext
from .core.validation import require_text, validate_config_text
from .models.base import ModelBackend
from .models.manager import ModelManager
from .streaming import stream_text


# Coordinate models, tools, and conversations for one Axon instance.
class Axon:
    # Resolve settings once and keep each client's state independent.
    def __init__(self, *, config: Config | ConfigSettings | None = None) -> None:
        with axon_errors("Client configuration", error_type=ConfigurationError):
            self._manager = ModelManager(resolve_config(config))  # Owns the resolved config and loaded models.
        self._lifecycle = Lifecycle()  # Tracks requests and background work.
        self._capabilities = CapabilityRegistry()  # Stores handlers and per-model grants.

    # Expose the configuration shared by this client's models.
    @property
    def config(self) -> Config:
        """self.config refers to the Config instance stored by ModelManager."""
        return self._manager.config

    # Register a backend under the name used in the model settings.
    def register_backend[T](self, name: str, backend: ModelBackend[T]) -> None:
        self._lifecycle.ensure_open()
        self._manager.register_backend(name, backend)

    # Register a handler before granting any model access to it.
    def register_capability(self, name: str, handler: Callable[..., object]) -> None:
        self._lifecycle.ensure_open()
        self._capabilities.register(name, handler)

    # Resolve the target model and reject disabled or unknown choices.
    def _select_model(self, model: str | None) -> str:
        # Only infer the model when there is exactly one choice.
        if model is None:
            enabled = [key for key, cfg in self.config.models.items() if cfg.enabled]

            if len(enabled) != 1:
                raise ConfigurationError("Specify model= or enable exactly one model.")

            return enabled[0]

        validate_config_text(model, "Model name")
        settings = self.config.models.get(model)

        if settings is None:
            raise MissingConfigurationError(f"Unknown model: {model}.")

        if not settings.enabled:
            raise AxonError(f"Model is disabled: {model}.")

        return model

    # Grant one model access to a registered capability.
    def give(self, name: str, *, model: str | None = None) -> None:
        self._lifecycle.ensure_open()
        self._capabilities.grant(name, model=self._select_model(model))

    # Close unstarted coroutines and observe already scheduled work after the caller leaves.
    @staticmethod
    def _discard_tool_result(task: asyncio.Task[object]) -> None:
        if task.cancelled() or task.exception() is not None:
            return

        result = task.result()
        if isinstance(result, asyncio.Future):  # Includes asyncio.Task.
            observe_failure(result)
        elif iscoroutine(result) and getcoroutinestate(result) == CORO_CREATED:
            result.close()

    # Run a permitted handler without blocking the event loop.
    async def _invoke_capability(self, *, model: str, name: str, arguments: dict[str, object]) -> object:
        handler = self._capabilities.resolve_granted(name, model=model)  # Checked against this model's grants.

        # Async handlers can run directly on the event loop.
        if iscoroutinefunction(handler):
            return await handler(**arguments)

        work = asyncio.to_thread(handler, **arguments)  # Run blocking handlers in a worker thread.
        task = self._lifecycle.track(asyncio.create_task(work))
        try:
            result = await wait_for_result(task)
        except asyncio.CancelledError:
            if task.done():
                self._discard_tool_result(task)
            else:
                task.add_done_callback(self._discard_tool_result)
            raise  # The lifecycle still waits for the worker during shutdown.

        # A synchronous wrapper may still return an awaitable.
        if isawaitable(result):
            return await result

        return result

    # Load the models marked for startup.
    async def create(self) -> None:
        # Keep shutdown from unloading models during startup.
        with axon_errors("Model startup"), self._lifecycle.request():
            await self._manager.load_all()

    # Scope instructions to one request without changing the session.
    def inject(self, *, instructions: str) -> RequestContext:
        self._lifecycle.ensure_open()
        validate_config_text(instructions, "Instructions")
        return RequestContext(instructions=instructions)

    # Build the current turn before adding any conversation history.
    def _prepare_request(self, text: str, model: str | None, context: RequestContext | None) -> tuple[str, list[Message]]:
        require_text(text, "Message must be a non-empty string.")

        selected = self._select_model(model)
        messages: list[Message] = []  # Messages for this request only.

        # Place temporary instructions ahead of the user message.
        if context is not None:
            if not isinstance(context, RequestContext):
                raise ValidationError("Expected a RequestContext.")

            validate_config_text(context.instructions, "Instructions")
            messages.append({"role": "system", "content": context.instructions})

        messages.append({"role": "user", "content": text})
        return selected, messages

    # Keep the request active until the caller finishes the turn.
    @asynccontextmanager
    async def _turn(self, session: Conversation | None) -> AsyncIterator[int | None]:
        with axon_errors("Request"), self._lifecycle.request():
            if session is None:
                yield None
                return

            if not isinstance(session, Conversation):
                raise ValidationError("Expected a Conversation.")

            # Serialize turns only when they share a conversation.
            async with session.turn() as revision:
                yield revision

    # Load the selected model and prepare its prompt under separate checkpoints.
    async def _load_turn(self, model: str, messages: list[Message], session: Conversation | None, coordinator: Coordinator) -> tuple[object, list[Message]]:
        resource = await coordinator.run(
            "model",
            lambda: self._manager.load(model),
        )

        history = session.get_messages() if session is not None else []  # Snapshot for this turn.
        prompt = messages[:-1] + history + messages[-1:]  # Instructions, history, then user input.

        # Trim a copy of the prompt so the conversation keeps its full history.
        async def prepare() -> list[Message]:
            count = getattr(resource, "count_tokens", None)  # Optional provider method.

            # Providers without a token counter receive the full prompt.
            if not callable(count):
                return prompt

            work = asyncio.to_thread(
                trim_history,
                prompt,
                count,
                context_length=self.config.models[model].context_length,
                max_new_tokens=self.config.generation.max_new_tokens,
            )

            task = self._lifecycle.track(asyncio.create_task(work))  # Shutdown waits for the token counter.
            return await wait_for_result(task)

        prepared = await coordinator.run("context", prepare)
        return resource, cast(list[Message], prepared)

    # Generate a complete reply and save it only after validation.
    async def execute(self, text: str, *, model: str | None = None, context: RequestContext | None = None, session: Conversation | None = None) -> str:
        async with self._turn(session) as revision:
            model, messages = self._prepare_request(text, model, context)

            tools = self._capabilities.granted_names(model)  # Permissions at the start of the turn.
            policies = self.config.checkpoints

            # Retrying generation could repeat a tool's external action.
            if tools:
                policies = {
                    **policies,
                    "generation": replace(policies["generation"], retries=0),
                }

            coordinator = Coordinator(policies)  # Fresh checkpoints for each request.

            # Apply one deadline across loading, prompt preparation, and generation.
            async with asyncio.timeout(self.config.runtime.request_timeout):
                resource, prompt = await self._load_turn(
                    model,
                    messages,
                    session,
                    coordinator,
                )

                result = await coordinator.run(
                    "generation",
                    lambda: self._generate(resource, model, prompt, tools),
                )

            reply = require_text(
                result,
                "Model returned an invalid reply.",
                error_type=AxonError,
            )

            # Commit only if the session still matches the starting revision.
            if session is not None and revision is not None:
                session.commit_turn(revision, text, reply)

            return reply

    # Choose the provider's generation method based on tool access.
    async def _generate(self, resource: object, model: str, messages: list[Message], tools: frozenset[str]) -> str:
        generate = getattr(resource, "generate", None)

        if not iscoroutinefunction(generate):
            raise AxonError(f"Model '{model}' requires an async generate() method.")

        generate_with_tools = getattr(resource, "generate_with_tools", None)

        # Use plain generation when either side lacks tool support.
        if not tools or not iscoroutinefunction(generate_with_tools):
            return await generate(messages, self.config.generation)

        active = True  # The callback is valid only during generation.

        # Limit each tool call to the permissions captured for this turn.
        async def invoke(name: str, arguments: dict[str, object]) -> object:
            if not active or not isinstance(name, str) or name not in tools:
                raise AxonError("Capability unavailable for this request.")

            if not isinstance(arguments, dict) or not all(
                isinstance(k, str) for k in arguments
            ):
                raise ValidationError("Tool arguments must be a dictionary with string keys.")

            with axon_errors(f"Capability '{name}'"):
                return await self._invoke_capability(
                    model=model,
                    name=name,
                    arguments=arguments,
                )

        try:
            return await generate_with_tools(
                messages,
                self.config.generation,
                tools=tools,
                invoke=invoke,
            )
        finally:
            active = False  # Reject later calls through a retained callback.

    # Stream one reply and save the turn only after the stream finishes.
    async def stream(self, text: str, *, model: str | None = None, context: RequestContext | None = None, session: Conversation | None = None, on_chunk: Callable[[str], Awaitable[None]] | None = None) -> AsyncGenerator[str, None]:
        async with self._turn(session) as revision:
            runtime = self.config.runtime  # Timeouts and switches for this client.

            if not runtime.enable_streaming:
                raise ConfigurationError("Streaming is disabled. Use execute().")

            model, messages = self._prepare_request(text, model, context)
            coordinator = Coordinator(self.config.checkpoints)  # Isolate this stream's checkpoints.

            resource, prompt = await self._load_turn(
                model,
                messages,
                session,
                coordinator,
            )

            stream = getattr(resource, "stream", None)  # Provider's streaming method.

            if not callable(stream) or iscoroutinefunction(stream):
                raise AxonError(f"Model '{model}' requires a streaming provider.")

            # Close every opened stream, including any failed startup attempts.
            async with AsyncExitStack() as opened:
                # Limit automatic retries to the first chunk.
                async def start() -> tuple[str, AsyncGenerator[str, None]]:
                    source = stream(prompt, self.config.generation)

                    if not isinstance(source, AsyncGenerator):
                        raise AxonError("Provider stream() must return an async generator.")

                    chunks = stream_text(
                        source,
                        runtime.text_stream,
                        on_chunk=on_chunk,
                    )

                    await opened.enter_async_context(aclosing(chunks))
                    first = await anext(chunks, None)

                    if first is None:
                        raise AxonError("Provider returned an empty stream.")

                    return first, chunks

                result = await coordinator.run(
                    "generation",
                    start,
                    use_policy_timeout=False,  # The stream times each chunk.
                )

                first, chunks = cast(
                    tuple[str, AsyncGenerator[str, None]],
                    result,
                )

                parts = [first]  # Retain chunks for the session history.
                yield first

                # Once output is visible, a retry would repeat text.
                async for chunk in chunks:
                    if session is not None:
                        parts.append(chunk)

                    yield chunk

            # Errors and early exits skip this commit.
            if session is not None and revision is not None:
                session.commit_turn(revision, text, "".join(parts))

    # Wait for active requests and workers before releasing models.
    async def shutdown(self) -> None:
        with axon_errors("Shutdown"):
            await self._lifecycle.drain()
            await self._manager.unload_all()
