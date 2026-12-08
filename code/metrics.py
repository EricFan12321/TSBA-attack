"""Distortion metrics in the attack input space."""
from __future__ import annotations

import math
import numpy as np


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("inputs must have equal, non-empty shapes")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def l2_distance(x: np.ndarray, y: np.ndarray) -> float:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("inputs must have equal, non-empty shapes")
    return float(np.linalg.norm((a - b).ravel()))


def l2_from_rmse(value: float, num_values: int) -> float:
    if value < 0 or num_values <= 0:
        raise ValueError("RMSE must be nonnegative and num_values positive")
    return float(value * math.sqrt(num_values))
