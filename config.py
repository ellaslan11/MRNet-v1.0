"""Experiment paths, defaults, reproducibility, and device selection."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

try:
    import torch
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR
SPLITS_JSON = ROOT_DIR / "splits.json"

DEFAULT_SEED = 42
DEFAULT_SPATIAL_SIZE = (256, 256)
DEFAULT_MAX_SLICES = 64


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Make Python, NumPy, and PyTorch RNGs deterministic (best effort on GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True):
    """Return CUDA if available and preferred, else CPU."""
    if torch is None:
        raise RuntimeError("get_device requires PyTorch; install torch.")
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
