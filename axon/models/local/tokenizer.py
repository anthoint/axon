from pathlib import Path

from torch import Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase, BatchEncoding

from ...core.errors import axon_errors
from ...core.types import Message


# Load the tokenizer from the same local directory as the model.
@axon_errors("Loading the tokenizer")
def load_tokenizer(path: Path) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


# Convert a formatted prompt into token IDs and an attention mask.
@axon_errors("Encoding the prompt")
def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> BatchEncoding:
    return tokenizer(
        text,
        add_special_tokens=False,  # The chat template already supplies special tokens.
        return_tensors="pt",  # Return PyTorch tensors.
        return_attention_mask=True,
    )


# Decode generated IDs without exposing the model's control tokens.
@axon_errors("Decoding generated tokens")
def decode(tokenizer: PreTrainedTokenizerBase, token_ids: Tensor) -> str:
    return tokenizer.decode(token_ids, skip_special_tokens=True)


# Format the conversation using the tokenizer's native chat template.
@axon_errors("Formatting the chat prompt")
def format_chat(tokenizer: PreTrainedTokenizerBase, messages: list[Message]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,  # Defer tokenization until encoding.
        add_generation_prompt=True,  # Mark where the assistant's reply begins.
    )
