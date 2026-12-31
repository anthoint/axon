import torch

from transformers import AutoModelForCausalLM, PreTrainedModel

from pathlib import Path

def resolve_model_path(source: str, directory: Path) -> Path:
    # Reject empty model sources.
    if not source.strip():
        raise ValueError("Model source cannot be empty.")

    path = Path(source)

    # Resolve relative paths against the weights directory.
    if not path.is_absolute():
        path = directory / path

    # Verify that the model directory exists.
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {path}.")

    return path.resolve()

def load_model(path: Path, device: torch.device, dtype: torch.dtype) -> PreTrainedModel:
    # Load the pretrained architecture and weights.
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        local_files_only=True,
    )

    # Transfer the model to the selected hardware.
    model.to(device)

    # Enable evaluation mode.
    model.eval()

    return model
