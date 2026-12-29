from typing import Protocol

from ...config import ModelConfig

class ModelBackend(Protocol):

    async def load(self, settings: ModelConfig) -> object:
        ...

    async def unload(self, model: object) -> None:
        ...