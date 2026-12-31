from transformers import PreTrainedTokenizerBase

from .config import Config
from .core.errors import InvalidMessageError
from .core.types import Message
from .models.tokenizer import format_chat

def prompt_budget(config: Config, name: str) -> int:
    # Retrieve the model configuration.
    settings = config.models.get(name)

    if settings is None:
        raise KeyError(f"Unknown model: {name}.")

    # Reserve space for generated tokens.
    reserved = config.generation.max_new_tokens

    if not 0 < reserved < settings.context_length:
        raise ValueError("max_new_tokens must be positive and smaller than context_length.")

    return settings.context_length - reserved

def count_tokens(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    # Count tokens without constructing PyTorch tensors.
    return len(tokenizer.encode(text))

def trim_history(tokenizer: PreTrainedTokenizerBase, messages: list[Message], budget: int) -> str:
    # Ensure the latest message belongs to the user.
    if not messages or messages[-1]["role"] != "user":
        raise InvalidMessageError("Expected a final user message.")

    # Preserve the initial system message.
    system = messages[:1] if messages[0]["role"] == "system" else []

    best = None

    # Expand the context backward through complete turns.
    for i in range(len(messages) - 1, len(system) - 1, -1):
        if messages[i]["role"] != "user":
            continue

        prompt = format_chat(tokenizer, system + messages[i:])

        if count_tokens(tokenizer, prompt) > budget:
            break

        best = prompt

    # Reject requests that cannot fit independently.
    if best is None:
        raise InvalidMessageError("The current request exceeds the prompt budget.")

    return best
