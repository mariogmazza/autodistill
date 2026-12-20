from __future__ import annotations

import importlib
from types import ModuleType


def require(module_name: str, install_hint: str) -> ModuleType:
    """
    Import an optional dependency, or raise an ImportError that says what to install.

    Args:
        module_name: The module to import, for example ``"transformers"``.
        install_hint: The pip arguments that install it, for example
            ``'"transformers>=5.0" torch'``.

    Returns:
        The imported module.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        raise ImportError(
            f"This model needs the '{module_name}' package. "
            f"Install it with: pip install {install_hint}"
        ) from error


def pick_device(device: str | None = None) -> str:
    """
    Return the device to run on: the one asked for, else CUDA when present, else CPU.
    """
    if device:
        return device

    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"

    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"

    return "cpu"


def to_numpy(value):
    """
    Turn a torch tensor (or anything array-like) into a numpy array.
    """
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "float") and getattr(value, "dtype", None) is not None:
        # bfloat16 tensors cannot be turned into numpy directly
        dtype_name = str(value.dtype)
        if "bfloat16" in dtype_name or "float16" in dtype_name:
            value = value.float()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)
