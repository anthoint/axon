import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ...core.errors import axon_errors
from ...core.lifecycle import wait_for_result
from ...core.types import Message
from ...settings.models import GenerationConfig, ModelConfig
from .device import resolve_device, resolve_dtype
from .inference import CheckpointStreamer, generate_text
from .loader import load_model, resolve_model_path
from .tokenizer import format_chat, load_tokenizer


# Pair a loaded language model with the tokenizer used for its prompts.
@dataclass(slots=True)
class LocalChat:
    model: PreTrainedModel  # Model loaded on the selected device.
    tokenizer: PreTrainedTokenizerBase  # Tokenizer from the same model directory.

    # Count tokens using the same template and special tokens as generation.
    @axon_errors("Counting prompt tokens")
    def count_tokens(self, messages: list[Message]) -> int:
        prompt = format_chat(self.tokenizer, messages)

        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    # Generate a complete reply in a worker thread.
    async def generate(self, messages: Sequence[Message], settings: GenerationConfig) -> str:
        stop = Event()  # Signal this worker if the request is cancelled.

        # Format the prompt and run inference outside the event loop.
        def produce() -> str:
            prompt = format_chat(self.tokenizer, list(messages))
            return generate_text(self.model, self.tokenizer, prompt, settings, stop=stop)

        worker = asyncio.create_task(asyncio.to_thread(produce))

        try:
            with axon_errors("Local generation"):
                return await wait_for_result(worker)
        except asyncio.CancelledError:
            stop.set()
            await asyncio.gather(worker, return_exceptions=True)
            raise  # Preserve cancellation after the worker stops.

    # Pause generation while the consumer processes each visible chunk.
    async def stream(self, messages: Sequence[Message], settings: GenerationConfig) -> AsyncGenerator[str, None]:
        stop = Event()  # Shared by the streamer and the stopping criterion.
        with axon_errors("Starting local streaming"):
            streamer = CheckpointStreamer(self.tokenizer, stop)  # Bridges the thread and event loop.

        # Feed generated text to the asynchronous consumer from a worker thread.
        def produce() -> None:
            try:
                prompt = format_chat(self.tokenizer, list(messages))
                generate_text(
                    self.model,
                    self.tokenizer,
                    prompt,
                    settings,
                    streamer,
                    stop=stop,
                )
            except BaseException:
                streamer.on_finalized_text("", stream_end=True)  # Wake a waiting consumer on failure.
                raise  # Keep the original worker error.

        worker = asyncio.create_task(asyncio.to_thread(produce))

        try:
            with axon_errors("Local streaming"):
                async for chunk in streamer:
                    # Resume the worker when the consumer requests the next chunk.
                    if chunk:
                        yield chunk
                        streamer.resume.set()

                await wait_for_result(worker)  # Surface errors after the stream ends.
        finally:
            stop.set()
            streamer.resume.set()  # Release a worker paused on the last chunk.
            await asyncio.gather(worker, return_exceptions=True)


# Load local model resources for the Axon client.
@dataclass(slots=True)
class PyTorchBackend:
    directory: Path  # Base directory for relative model paths.

    # Keep file reads and model initialization off the event loop.
    async def load(self, settings: ModelConfig) -> LocalChat:
        # Resolve the hardware and load both resources from the same directory.
        def load_local() -> LocalChat:
            path = resolve_model_path(settings.source, self.directory)
            device = resolve_device(settings.device)  # Configured device or automatic selection.
            dtype = resolve_dtype(settings.dtype, device)  # Precision for this device.
            tokenizer = load_tokenizer(path)
            model = load_model(path, device, dtype)

            return LocalChat(model, tokenizer)

        with axon_errors("Loading a local model"):
            return await asyncio.to_thread(load_local)

    # Leave resource release to the manager once active workers finish.
    async def unload(self, model: LocalChat) -> None:
        pass
