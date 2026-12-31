import torch
import platform

from typing import TypedDict


def resolve_device(requested: str) -> torch.device:
    # Automatically select available hardware.
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    # Validate supported devices.
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {requested}.")

    # Prevent unavailable GPU selection.
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    return torch.device(requested)

def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    # Automatically select numerical precision.

    if requested == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        return torch.float32

    # Supported numerical formats.
    types = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    # Validate requested precision.
    dtype = types.get(requested)

    if dtype is None:
        raise ValueError(f"Unsupported dtype: {requested}.")
    
    return dtype

class DeviceInfo(TypedDict):
    device_type: str # Active compute device.
    name: str # Hardware name.

def get_device_info(device: torch.device) -> DeviceInfo:
    # Retrieve hardware name.
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    else:
        name = platform.processor() or "CPU"

    return {
        "device_type": device.type,
        "name": name,
    }

class MemoryInfo(TypedDict):
    free_bytes: int
    total_bytes: int 

def get_memory_info(device: torch.device) -> MemoryInfo | None:
    # Skip devices without any CUDA memory.
    if device.type != "cuda":
        return None 

    # Retrieve current GPU memory statistics.
    free, total = torch.cuda.mem_get_info(device)

    return {
        "free_bytes": free,
        "total_bytes": total,
    }
