"""Shared utilities: reproducibility and filesystem helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


def set_random_seed(seed: int) -> None:
    """Set random seeds for Python and NumPy (estimators use ``random_state`` explicitly)."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_parent_dir(file_path: str | Path) -> None:
    """Create parent directories for a file path if they do not exist."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
