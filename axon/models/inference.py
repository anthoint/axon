import torch

from dataclasses import asdict
from threading import Event
from collections.abc import AsyncIterator

from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    AsyncTextIteratorStreamer,
    StoppingCriteria,
    StoppingCriteriaList,
)

from .tokenizer import (encode, decode)
from ..config import (GenerationConfig, StreamTimeoutConfig)

class StopOnSignal(StoppingCriteria):
    def __init__(self, stop: Event) -> None:
        self.stop = stop

    def __call__(self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor, ...] | None, **kwargs: object) -> torch.BoolTensor:
        # Check whether generation should stop.
        return torch.full(
            (input_ids.shape[0],),
            self.stop.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )

@torch.inference_mode()
def generate_text(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, text: str, settings: GenerationConfig, streamer: AsyncTextIteratorStreamer | None = None, *, stop: Event | None = None) -> str:
    # Encode input and transfer tensors to model hardware.
    inputs = encode(tokenizer, text).to(model.device)

    # Record the original input length.
    prompt_length = inputs["input_ids"].shape[1]

    # Register stopping conditions.
    criteria = StoppingCriteriaList()

    if stop is not None:
        criteria.append(StopOnSignal(stop))

    # Generate with cancellation support.
    output = model.generate(**inputs, streamer=streamer, stopping_criteria=criteria, **asdict(settings))

    # Decode only newly generated tokens.
    return decode(tokenizer, output[0, prompt_length:])

# Pause generation while Python handles required checkpoints.
class CheckpointStreamer(AsyncTextIteratorStreamer):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, stop: Event) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)

        self._stop = stop
        self.resume = Event()

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        self.resume.clear()
        super().on_finalized_text(text, stream_end)

        # Wait for permission to continue generation.
        if text and not stream_end and not self._stop.is_set():
            self.resume.wait()

def create_streamer(tokenizer: PreTrainedTokenizerBase) -> AsyncTextIteratorStreamer:
    return AsyncTextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

# Switch to the idle timeout after the first streamer event.
async def stream_text(streamer: AsyncTextIteratorStreamer, timeouts: StreamTimeoutConfig) -> AsyncIterator[str]:
    """Axon._stream_generate() passes self.config.runtime.text_stream as timeouts."""
    streamer.timeout = timeouts.first_chunk_timeout

    async for chunk in streamer:
        streamer.timeout = timeouts.idle_timeout

        if chunk:
            yield chunk