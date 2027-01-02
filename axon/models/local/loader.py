import torch

from transformers import AutoModelForCausalLM, PreTrainedModel

from pathlib import Path

from ...core.errors import ConfigurationError, axon_errors
from ...core.validation import validate_config_text


# Resolve a configured model source to an existing local directory.
@axon_errors("Model path resolution", error_type=ConfigurationError)
def resolve_model_path(source: str, directory: Path) -> Path:
    validate_config_text(source, "model.source")

    path = Path(source)  # Model source from the resolved settings.

    # Look up relative sources under the instance's weights directory.
    if not path.is_absolute():
        path = directory / path

    if not path.is_dir():
        raise ConfigurationError(f"Model directory not found: {path}.")

    return path.resolve()


# Load local weights at the selected precision and prepare the model for inference.
@axon_errors("Loading local model weights")
def load_model(path: Path, device: torch.device, dtype: torch.dtype) -> PreTrainedModel:
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        local_files_only=True,  # Never download weights during startup.
    )

    model.to(device)
    model.eval()  # Disable training behavior such as dropout.
    return model
