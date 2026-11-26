"""
device.py - choose where the models run and manage memory.

Rules (from the project specification):
  * Device order: CUDA GPU (NVIDIA)  ->  Apple MPS (M1/M2/M3/M4 Macs)  ->  CPU.
    Set the environment variable T2M_DEVICE=cpu (or cuda / mps) to force one.
  * float16 is used ONLY for AudioLDM 2 and MusicGen-Melody, and ONLY on CUDA.
    Everything else (and everything on MPS / CPU) uses float32.
  * Models are loaded lazily (the first time they are needed) and cached.
  * Before a model is loaded, `make_room_for()` unloads other models if there is
    not enough free memory (GPU memory on CUDA, system RAM on a Mac or CPU),
    so a 4-8 GB GPU or an 8-16 GB Mac can run one big model at a time.
  * `unload_all_models()` frees everything (the app's "Free GPU memory" button).
  * If PyTorch cannot be imported (not installed, or its DLLs blocked by Windows
    Smart App Control), this module still imports: the app opens, and only the
    generation buttons report the problem.
"""

import gc
import os
from typing import Callable, Dict

# On Apple Silicon, let operations that MPS does not support yet run on the CPU
# instead of crashing. Must be set before PyTorch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

try:
    import torch
    TORCH_ERROR = None
except Exception as _error:  # ImportError, or OSError when Windows blocks torch's DLLs
    torch = None
    TORCH_ERROR = f"{type(_error).__name__}: {_error}"

# Models that are allowed to run in half precision on CUDA.
FP16_MODELS = {"audioldm2", "melody"}


def torch_available() -> bool:
    """True if PyTorch was imported successfully."""
    return torch is not None


def require_torch() -> None:
    """Raise a clear error if PyTorch is missing (called before any model is loaded)."""
    if torch is None:
        raise RuntimeError(
            "PyTorch could not be loaded on this machine, so the models cannot run here "
            f"({TORCH_ERROR}). Use the Colab notebook (notebooks/Text2Music_Colab.ipynb) "
            "for generation; the Gallery, Results and How-it-works tabs still work.")


def _cuda() -> bool:
    return torch is not None and torch.cuda.is_available()


def _mps() -> bool:
    return (torch is not None and getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available())


def get_device() -> str:
    """Return 'cuda', 'mps' or 'cpu' - the best device available (or the one forced by T2M_DEVICE)."""
    forced = os.environ.get("T2M_DEVICE", "").strip().lower()
    if forced in {"cuda", "mps", "cpu"}:
        return forced
    if _cuda():
        return "cuda"
    if _mps():
        return "mps"
    return "cpu"


def get_dtype(model_kind: str):
    """
    Pick the number format (torch.float16 or torch.float32) for a model.

    model_kind is one of 'musicgen', 'audioldm2', 'melody', 'clap', 'ast'.
    """
    require_torch()
    if get_device() == "cuda" and model_kind in FP16_MODELS:
        return torch.float16
    return torch.float32


def synchronize() -> None:
    """Wait for all queued GPU work to finish (needed for honest timing on CUDA and MPS)."""
    device = get_device()
    if device == "cuda" and _cuda():
        torch.cuda.synchronize()
    elif device == "mps" and _mps():
        torch.mps.synchronize()


def gpu_total_gb() -> float:
    """Total memory of CUDA GPU 0 in GB, or 0.0 when there is no CUDA GPU."""
    if not _cuda():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024**3


def gpu_used_gb() -> float:
    """GPU memory currently held by PyTorch tensors, in GB (CUDA or MPS)."""
    if get_device() == "cuda" and _cuda():
        return torch.cuda.memory_allocated(0) / 1024**3
    if get_device() == "mps" and _mps():
        return torch.mps.current_allocated_memory() / 1024**3
    return 0.0


def ram_total_gb() -> float:
    """Total system RAM in GB (on a Mac this is the unified memory shared with the GPU)."""
    try:
        import psutil
        return psutil.virtual_memory().total / 1024**3
    except Exception:
        return 0.0


def ram_available_gb() -> float:
    """System RAM that is free right now, in GB."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1024**3
    except Exception:
        return float("inf")


def device_summary() -> str:
    """A one-line human readable description, e.g. 'CUDA GPU - RTX 4050 (6.0 GB)'."""
    if torch is None:
        return "PyTorch not available on this machine - live generation disabled (use the Colab notebook)"
    device = get_device()
    if device == "cuda":
        return f"CUDA GPU - {torch.cuda.get_device_name(0)} ({gpu_total_gb():.1f} GB)"
    if device == "mps":
        return f"Apple Silicon GPU (MPS) - {ram_total_gb():.0f} GB unified memory"
    return "CPU only (no GPU used) - generation will be slow, fast mode recommended"


# --------------------------------------------------------------------------
# Model registry: every module that loads a model registers a function that
# unloads it (and one that says whether it is loaded).
# --------------------------------------------------------------------------
_UNLOADERS: Dict[str, Callable[[], None]] = {}
_IS_LOADED: Dict[str, Callable[[], bool]] = {}

# Rough memory (GB) each model needs while generating: weights + working memory.
# CUDA uses float16 for AudioLDM 2 and Melody; MPS / CPU use float32 (about twice as big).
VRAM_NEEDED_GB = {"musicgen": 3.0, "audioldm2": 3.2, "melody": 4.3, "clap": 0.9, "ast": 0.6}
RAM_NEEDED_GB = {"musicgen": 3.5, "audioldm2": 6.0, "melody": 8.0, "clap": 1.0, "ast": 0.6}

# When memory is short, unload in this order (biggest first).
_UNLOAD_ORDER = ["melody", "audioldm2", "musicgen", "ast", "clap"]


def register_model(name: str, unload_fn: Callable[[], None], is_loaded_fn: Callable[[], bool]) -> None:
    """Remember how to unload the model called `name` and how to tell if it is loaded."""
    _UNLOADERS[name] = unload_fn
    _IS_LOADED[name] = is_loaded_fn


def loaded_models() -> list:
    """Names of the models currently in memory."""
    return [name for name, is_loaded in _IS_LOADED.items() if is_loaded()]


def free_memory() -> None:
    """Run the garbage collector and give cached GPU memory back (CUDA or MPS)."""
    gc.collect()
    if _cuda():
        torch.cuda.empty_cache()
    if _mps():
        torch.mps.empty_cache()


def unload_all_models() -> None:
    """Unload every cached model and free the memory (the app's 'Free GPU memory' button)."""
    for unload_fn in _UNLOADERS.values():
        unload_fn()
    free_memory()


def free_memory_gb() -> float:
    """
    Memory available for the next model, in GB: free GPU memory on CUDA,
    free system RAM on MPS (unified memory) and CPU.
    """
    free_memory()
    if get_device() == "cuda" and _cuda():
        free_bytes, _ = torch.cuda.mem_get_info()
        return free_bytes / 1024**3
    return ram_available_gb()


def make_room_for(model_name: str) -> None:
    """
    Before loading `model_name`, unload other models - but only if there is not
    enough free memory for it. On a big machine everything stays loaded; on a
    small GPU or Mac the models take turns.
    """
    if torch is None:
        return
    table = VRAM_NEEDED_GB if get_device() == "cuda" else RAM_NEEDED_GB
    needed = table.get(model_name, 1.0)
    for other in _UNLOAD_ORDER:
        if free_memory_gb() >= needed:
            return
        if other != model_name and other in _IS_LOADED and _IS_LOADED[other]():
            _UNLOADERS[other]()


def is_out_of_memory(error: BaseException) -> bool:
    """True if the exception is a GPU / system out-of-memory error."""
    if torch is not None and isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    text = str(error).lower()
    return "out of memory" in text or "mps backend out of memory" in text


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS) so a run can be reproduced."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))
    require_torch()
    torch.manual_seed(seed)          # also seeds CUDA and MPS generators
    if _cuda():
        torch.cuda.manual_seed_all(seed)
