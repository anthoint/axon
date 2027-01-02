from collections.abc import Callable

from .core.errors import ConfigurationError, ValidationError, axon_errors
from .core.types import Message


# Keep the newest complete turns that fit alongside the current request.
@axon_errors("Preparing the prompt")
def trim_history(messages: list[Message], count_tokens: Callable[[list[Message]], int], *, context_length: int, max_new_tokens: int) -> list[Message]:
    if not 0 < max_new_tokens < context_length:
        raise ConfigurationError("max_new_tokens must be positive and below context_length.")

    if not messages or messages[-1]["role"] != "user":
        raise ValidationError("Expected a final user message.")

    budget = context_length - max_new_tokens  # Tokens available for the prompt.
    starts = [index for index, message in enumerate(messages) if message["role"] == "user"]  # Turn boundaries.
    system = [item for item in messages[:starts[0]] if item["role"] == "system"]  # Keep leading instructions.

    left, right = 0, len(starts)  # Search over turns instead of individual messages.

    # Binary search for the earliest turn that still fits.
    while left < right:
        mid = (left + right) // 2
        if count_tokens(system + messages[starts[mid]:]) <= budget:
            right = mid
        else:
            left = mid + 1

    # Fail if the required instructions and current message alone are too long.
    if left == len(starts):
        raise ValidationError("The current request exceeds the prompt budget.")

    return system + messages[starts[left]:]
