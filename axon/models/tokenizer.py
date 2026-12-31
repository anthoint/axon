from pathlib import Path
from torch import Tensor

from transformers import (AutoTokenizer, PreTrainedTokenizerBase, BatchEncoding)

from ..core.types import Message

def load_tokenizer(path: Path) -> PreTrainedTokenizerBase:
    # Load the tokenizer associated with the model.
    return AutoTokenizer.from_pretrained(path, local_files_only=True)

def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> BatchEncoding:
    # Convert text into PyTorch tensors.
    return tokenizer(text, return_tensors="pt", return_attention_mask=True)

def decode(tokenizer: PreTrainedTokenizerBase, token_ids: Tensor) -> str:
    # Convert token IDs back into readable text.
    return tokenizer.decode(token_ids, skip_special_tokens=True)

def format_chat(tokenizer: PreTrainedTokenizerBase, messages: list[Message]) -> str:
    # Apply the model's native conversation format.
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)