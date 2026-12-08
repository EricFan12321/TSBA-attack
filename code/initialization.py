"""Shared, seeded Gaussian initialization for untargeted decision attacks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class InitializationResult:
    adversarial: np.ndarray
    base_evaluations: int
    sigma_used: float
    attempts: int


def find_initial_adversarial(clean: np.ndarray, clean_label: int, predict,
                             *, seed: int, initial_sigma: float,
                             max_attempts: int, clip_min: float = 0.0,
                             clip_max: float = 1.0,
                             evaluations_per_prediction: int = 1) -> InitializationResult:
    """Double the Gaussian perturbation norm until a non-clean label is found.

    `predict` must be the frozen target prediction rule. Each call is one oracle
    call; return its base-model forward cost in the predictor adapter if the
    target uses randomized smoothing.
    """
    if initial_sigma <= 0 or max_attempts <= 0 or evaluations_per_prediction <= 0:
        raise ValueError("initial_sigma and max_attempts must be positive")
    clean = np.asarray(clean, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(clean.shape).astype(np.float32)
    noise_norm = float(np.linalg.norm(noise.ravel()))
    if noise_norm == 0:
        raise RuntimeError("sampled a zero initialization direction")
    for attempt in range(max_attempts):
        sigma = initial_sigma * (2 ** attempt)
        candidate = np.clip(clean + (sigma / noise_norm) * noise, clip_min, clip_max)
        if int(predict(candidate)) != int(clean_label):
            attempts = attempt + 1
            return InitializationResult(candidate, attempts * evaluations_per_prediction,
                                        sigma, attempts)
    raise RuntimeError(f"no adversarial initialization found in {max_attempts} attempts")


def cache_key(dataset: str, target: str, image_id: str, seed: int) -> str:
    raw = f"{dataset}\0{target}\0{image_id}\0{seed}".encode()
    return hashlib.sha256(raw).hexdigest()


def save_cache(path: Path, result: InitializationResult, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, adversarial=result.adversarial,
                        base_evaluations=result.base_evaluations,
                        sigma_used=result.sigma_used, attempts=result.attempts,
                        metadata_json=json.dumps(metadata, sort_keys=True))


def load_cache(path: Path) -> tuple[InitializationResult, dict]:
    with np.load(path, allow_pickle=False) as data:
        result = InitializationResult(
            adversarial=data["adversarial"],
            base_evaluations=int(data["base_evaluations"]),
            sigma_used=float(data["sigma_used"]),
            attempts=int(data["attempts"]),
        )
        metadata = json.loads(str(data["metadata_json"].item()))
    return result, metadata
