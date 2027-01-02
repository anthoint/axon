from ...core.errors import ConfigurationError, axon_errors


# Report dependency failures only when the application selects the local backend.
with axon_errors("Importing the PyTorch and Transformers backend", error_type=ConfigurationError):
    from .backend import PyTorchBackend


__all__ = ["PyTorchBackend"]
