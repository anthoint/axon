import asyncio 

from pathlib import Path
from dataclasses import dataclass

from transformers import PreTrainedModel
from transformers import PreTrainedTokenizerBase

from ..tokenizer import load_tokenizer
from ..device import (resolve_device, resolve_dtype)
from ..loader import (resolve_model_path, load_model)

from ...config import ModelConfig


@dataclass(frozen=True, slots=True)
class TextModel:
    model: PreTrainedModel # Loaded neural network
    tokenizer: PreTrainedTokenizerBase # Associated tokenizer


class PyTorchBackend:
    def __init__(self, directory: Path):
        self._directory = directory

    async def load(self, settings: ModelConfig) -> TextModel:
        # Resolve model requirements
        path = resolve_model_path(settings.source, self._directory)
        device = resolve_device(settings.device)
        dtype = resolve_dtype(settings.dtype, device)

        # Load associated tokenizer and model
        tokenizer = await asyncio.to_thread(load_tokenizer, path)
        model = await asyncio.to_thread(load_model, path, device, dtype)

        return TextModel(model=model, tokenizer=tokenizer)

    async def unload(self, model: object) -> None:
        # ModelManager releases its reference
        pass