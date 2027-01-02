import torch
import platform
from typing import TypedDict


# Resolve the configured device and reject unavailable CUDA requests.
def resolve_device(requested: str) -> torch.device:
    # Prefer CUDA only when automatic selection is enabled.
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    if requested not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {requested}.")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    return torch.device(requested)


# Translate a precision setting into a PyTorch data type.
def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:

    # Use reduced precision on CUDA and full precision on the CPU by default.
    if requested == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        return torch.float32

    types = {  # Explicit precision names accepted in settings.
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = types.get(requested)
    if dtype is None:
        raise ValueError(f"Unsupported dtype: {requested}.")

    return dtype


# Describe the selected hardware for diagnostics.
class DeviceInfo(TypedDict):
    device_type: str  # PyTorch device type.
    name: str  # Hardware name for display.


# Look up the name of the active GPU or CPU.
def get_device_info(device: torch.device) -> DeviceInfo:
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    else:
        name = platform.processor() or "CPU"

    return {
        "device_type": device.type,
        "name": name,
    }


# Represent a snapshot of device memory in bytes.
class MemoryInfo(TypedDict):
    free_bytes: int  # Memory available at the time of the query.
    total_bytes: int  # Total memory reported for this device.


# Read the GPU's current memory availability.
def get_memory_info(device: torch.device) -> MemoryInfo | None:
    # This query only reports CUDA memory.
    if device.type != "cuda":
        return None

    free, total = torch.cuda.mem_get_info(device)  # Both values are in bytes.

    return {
        "free_bytes": free,
        "total_bytes": total,
    }
