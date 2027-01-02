import torch
from dataclasses import asdict
from threading import Event

from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    AsyncTextIteratorStreamer,
    StoppingCriteria,
    StoppingCriteriaList,
)

from .tokenizer import encode, decode
from ...core.errors import axon_errors
from ...settings.models import GenerationConfig


# Connect cancellation in the Axon client to the Transformers generation loop.
class StopOnSignal(StoppingCriteria):
    # Share the request's stop signal with the generation worker.
    def __init__(self, stop: Event) -> None:
        self.stop = stop  # Set by the local backend on cancellation.

    # Return one stop decision per sequence on the same device as the inputs.
    def __call__(self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor, ...] | None, **kwargs: object) -> torch.BoolTensor:
        return torch.full(
            (input_ids.shape[0],),
            self.stop.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )


# Generate a reply without tracking gradients and return only the new text.
@axon_errors("Local text generation")
@torch.inference_mode()
def generate_text(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, text: str, settings: GenerationConfig, streamer: AsyncTextIteratorStreamer | None = None, *, stop: Event | None = None) -> str:
    inputs = encode(tokenizer, text).to(model.device)  # Prompt tensors on the model's device.
    prompt_length = inputs["input_ids"].shape[1]  # Offset of the first generated token.
    criteria = StoppingCriteriaList()  # Per-request stopping rules.

    # Register a stopping criterion only when the caller supplied a signal.
    if stop is not None:
        criteria.append(StopOnSignal(stop))

    output = model.generate(
        **inputs,
        streamer=streamer,  # Optional destination for incremental output.
        stopping_criteria=criteria,
        **asdict(settings),  # Generation settings passed as keyword arguments.
    )

    return decode(tokenizer, output[0, prompt_length:])


# Pause the worker while the consumer handles a chunk and its checkpoints.
class CheckpointStreamer(AsyncTextIteratorStreamer):
    # Skip prompt tokens and share the worker's cancellation signal.
    def __init__(self, tokenizer: PreTrainedTokenizerBase, stop: Event) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)

        self._stop = stop  # Also checked by StopOnSignal.
        self.resume = Event()  # Set when the consumer is ready for more.

    # Publish each chunk before waiting for the consumer to resume generation.
    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        self.resume.clear()  # Clear before publishing so a fast reply cannot be lost.
        super().on_finalized_text(text, stream_end)

        # Empty events and the final event need no acknowledgement.
        if text and not stream_end and not self._stop.is_set():
            self.resume.wait()
