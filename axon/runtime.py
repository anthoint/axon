import asyncio

from threading import Event
from typing import Self, cast
from contextlib import aclosing

from collections.abc import (AsyncIterator, AsyncGenerator, Awaitable, Callable)

from .config import Config, GenerationConfig
from .models.manager import ModelManager
from .models.backends.pytorch import PyTorchBackend, TextModel
from .models.inference import (CheckpointStreamer, generate_text, create_streamer, stream_text)
from .context import (prompt_budget, trim_history)

from .conversation import Conversation

from .core.coordinator import Coordinator
from .core.errors import AxonError
from .core.lifecycle import Lifecycle
from .core.validation import (validate_message, validate_reply, require_model)


class Axon:
    # Store the model manager for reuse across requests.
    def __init__(self, manager: ModelManager) -> None:
        """The caller or Axon.from_config() supplies the ModelManager instance."""
        self._manager = manager
        self._lifecycle = Lifecycle()

    # Create an Axon instance with a PyTorch backend.
    @classmethod
    def from_config(cls, config: Config) -> Self:
        """The CLI passes the config instance imported from config.py."""
        manager = ModelManager(config)
        manager.register_backend("pytorch", PyTorchBackend(config.instance.model_path))
        return cls(manager)

    # Return the active configuration.
    @property
    def config(self) -> Config:
        """self.config refers to the Config instance stored by ModelManager."""
        return self._manager.config

    # Load the models marked for startup.
    async def start(self) -> None:
        with self._lifecycle.request():
            await self._manager.load_all()

    # Unload all models held by the manager.
    async def shutdown(self) -> None:
        await self._lifecycle.drain()
        await self._manager.unload_all()

    # Load the selected model and build a prompt that fits its context window.
    async def _prepare_turn(
        self, name: str, session: Conversation, text: str, coordinator: Coordinator) -> tuple[TextModel, str]:
        """chat() or stream_chat() creates the Coordinator for this turn."""
        validate_message(text)

        messages = session.get_messages()
        messages.append({"role": "user", "content": text})

        loaded = await coordinator.run("model", lambda: self._manager.load(name))
        resource = require_model(loaded, TextModel, name)

        budget = prompt_budget(self.config, name)

        # Keep the worker tracked if the context checkpoint times out.
        async def build_prompt() -> str:
            work = asyncio.to_thread(trim_history, resource.tokenizer, messages, budget)
            task = self._lifecycle.track(asyncio.create_task(work))
            return await asyncio.shield(task)

        prompt = await coordinator.run("context", build_prompt)

        if not isinstance(prompt, str):
            raise TypeError("Expected a text prompt.")

        return (resource, prompt)

    # Track the entire request, including model loading.
    async def generate(self, name: str, text: str) -> str:
        """ModelManager.load() supplies the TextModel and its tokenizer."""
        with self._lifecycle.request():
            resource = require_model(await self._manager.load(name), TextModel, name)
            return await self._generate(resource, text, self.config.generation)

    # Run inference in a worker thread and signal it to stop on cancellation.
    async def _generate(self, resource: TextModel, text: str, settings: GenerationConfig) -> str:
        """generate() and chat() pass self.config.generation as settings."""
        stop = Event()

        work = asyncio.to_thread(
            generate_text,
            resource.model,
            resource.tokenizer,
            text,
            settings,
            stop=stop,
        )

        task = self._lifecycle.track(asyncio.create_task(work))

        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            stop.set()
            await asyncio.shield(task)
            raise # Preserve the caller's cancellation.

    # Stream a standalone reply one chunk at a time.
    async def stream_generate(self, name: str, text: str) -> AsyncIterator[str]:
        with self._lifecycle.request():
            resource = require_model(await self._manager.load(name), TextModel, name)

        async with aclosing(self._stream_generate(resource, text, self.config.generation)) as stream:
            async for chunk in stream:
                yield chunk

    # Yield text from the worker and stop it when the stream closes.
    async def _stream_generate(self, resource: TextModel, text: str, settings: GenerationConfig, *, pause_for_checkpoints: bool = False) -> AsyncGenerator[str, None]:
        """stream_chat() determines whether checkpoint pauses are required."""
        stop = Event()

        if pause_for_checkpoints:
            streamer = CheckpointStreamer(resource.tokenizer, stop)
        else:
            streamer = create_streamer(resource.tokenizer)

        # Feed generated tokens into the streamer from the worker thread.
        def produce() -> None:
            try:
                generate_text(
                    resource.model,
                    resource.tokenizer,
                    text,
                    settings,
                    streamer,
                    stop=stop,
                )
            except Exception:
                streamer.end()
                raise # Re-raise the original generation exception.

        work = asyncio.to_thread(produce)
        task = self._lifecycle.track(asyncio.create_task(work))

        try:
            async for chunk in stream_text(streamer, self.config.runtime.text_stream):
                yield chunk

                # Resume generation after checkpoint processing.
                if isinstance(streamer, CheckpointStreamer):
                    streamer.resume.set()
        finally:
            stop.set()

            # Release paused workers during cancellation.
            if isinstance(streamer, CheckpointStreamer):
                streamer.resume.set()

            await asyncio.shield(task)

    # Generate a reply and save the completed turn in conversation history.
    async def chat(self, name: str, session: Conversation, text: str) -> str:
        """session.turn() supplies the current conversation revision."""
        self._lifecycle.ensure_open()

        async with session.turn() as revision:
            with self._lifecycle.request():
                coordinator = Coordinator(self.config.checkpoints)
                resource, prompt = await self._prepare_turn(name, session, text, coordinator)

                result = await coordinator.run("generation", lambda: self._generate(resource, prompt, self.config.generation))

                reply = cast(str, result)
                session.commit_turn(revision, text, reply)

                return reply

    # Stream the reply and save the turn only after generation succeeds.
    async def stream_chat(self, name: str, session: Conversation, text: str, *, on_chunk: Callable[[str, Coordinator], Awaitable[None]] | None = None) -> AsyncIterator[str]:
        """session.turn() supplies the current conversation revision."""
        self._lifecycle.ensure_open()

        async with session.turn() as revision:
            with self._lifecycle.request():
                coordinator = Coordinator(self.config.checkpoints)

                wait_timeout = self.config.runtime.text_stream.checkpoint_wait_timeout

                async with asyncio.timeout(wait_timeout):
                    resource, prompt = await self._prepare_turn(name, session, text, coordinator)

                queue: asyncio.Queue[str | None] = asyncio.Queue()
                chunks: list[str] = []

                # Feed the queue and assemble the reply for history.
                async def produce() -> str:
                    if chunks:
                        raise AxonError("Cannot retry a partially streamed reply.")

                    stream = self._stream_generate(resource, prompt, self.config.generation, pause_for_checkpoints=on_chunk is not None)

                    async with aclosing(stream):
                        async for chunk in stream:
                            chunks.append(chunk)
                            queue.put_nowait(chunk)

                            # Allow checkpoint processing before generation resumes.
                            if on_chunk is not None:
                                async with asyncio.timeout(wait_timeout):
                                    await on_chunk(chunk, coordinator)

                    return "".join(chunks)

                # Streaming manages its own first-token and idle timeouts.
                work = coordinator.run("generation", produce, use_policy_timeout=False)

                task = self._lifecycle.track(asyncio.create_task(work))
                task.add_done_callback(lambda _: queue.put_nowait(None))

            # Let shutdown drain the producer even if the caller pauses.
            try:
                while (chunk := await queue.get()) is not None:
                    yield chunk
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise # Preserve cancellation or early closure.

            reply = cast(str, await task)

            session.commit_turn(revision, text, reply)
