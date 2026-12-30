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
from ..config import (GenerationConfig, RuntimeConfig)

class StopOnSignal(StoppingCriteria):
    def __init__(self, stop: Event) -> None:
        self.stop = stop

    def __call__(self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor, ...] | None, **kwargs: object) -> torch.BoolTensor:
        # Check whether generation should stop
        return torch.full(
            (input_ids.shape[0],),
            self.stop.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )

@torch.inference_mode()
def generate_text(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, text: str, settings: GenerationConfig, streamer: AsyncTextIteratorStreamer | None = None, *, stop: Event | None = None) -> str:
    # Encode input and transfer tensors to model hardware
    inputs = encode(tokenizer, text).to(model.device)

    # Record original input length
    prompt_length = inputs["input_ids"].shape[1]

    # Register stopping conditions
    criteria = StoppingCriteriaList()

    if stop is not None:
        criteria.append(StopOnSignal(stop))

    # Generate with cancellation support
    output = model.generate(**inputs, streamer=streamer, stopping_criteria=criteria, **asdict(settings))

    # Decode only newly generated tokens
    return decode(tokenizer, output[0, prompt_length:])

def create_streamer(tokenizer: PreTrainedTokenizerBase) -> AsyncTextIteratorStreamer:
    return AsyncTextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

# Switch to the idle timeout after the first streamer event.
async def stream_text(streamer: AsyncTextIteratorStreamer, runtime: RuntimeConfig) -> AsyncIterator[str]:
    """Axon._stream_generate() supplies the streamer and self.config.runtime."""
    streamer.timeout = runtime.first_token_timeout

    async for chunk in streamer:
        streamer.timeout = runtime.inter_token_timeout

        if chunk:
            yield chunk