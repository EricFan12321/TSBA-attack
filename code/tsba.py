"""TSBA (Tangent Subspace Boundary Attack), the version described in the revised
manuscript (Section 3; called TSBA-E during development).

Each iteration:
  1. Direction estimation: K sign queries at probe points x_t + rho*||v_t||*u_i, with
     u_i drawn from the low-frequency DCT subspace and made orthogonal to the source
     direction v_t = x_t - x_o; the baseline-subtracted sign average gives g_t.
  2. Step and candidate validation: x' = clip(x_t + eta*||v_t||*g_t), queried once;
     if not adversarial (or its projection is not closer), the step is halved along
     the same direction, at most R times.
  3. Boundary projection: warm-started binary search on the segment x_o -> x' with
     tolerance eps * RMSE(x_t).
Every label query goes through the counting oracle.

The original TSBA (one random direction per step, absolute tolerance) and TSBA-R were
removed on 2026-12-08; see backups/code_before_TSBA-E_only_2026-12-08.tar.gz.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from query_oracle import CountingOracle, QueryBudgetExceeded
from subspace import DCTSubspace


@dataclass(frozen=True)
class TSBAParams:
    """TSBA settings. Defaults are the ImageNet values frozen after calibration
    (results/calibration/imagenet/resnet50, 2026-12-08). Per-dataset values, including
    the DCT block (ImageNet 28x28, CIFAR-10 8x8), are in experiment_config.json
    (tsba.per_dataset); experiment code should read them from there."""
    step_fraction: float = 0.6               # eta: step = eta * ||v_t||
    estimation_samples: int = 20             # K probes per iteration
    estimation_probe_fraction: float = 0.05  # rho: probe radius = rho * ||v_t||
    max_invalid_candidate_retries: int = 8   # R: step halvings per iteration
    relative_tolerance: float = 0.01         # eps: bisection tolerance = eps * RMSE(x_t)
    warm_start_margin: float = 0.1           # mu: first bisection probe inside the boundary
    max_failed_rounds: int = 3               # F: stop after F consecutive failed rounds
    max_iterations: int = 10000              # T_max
    clip_min: float = 0.0
    clip_max: float = 1.0
    # Ablation switch. "binary_search" (TSBA) projects each adversarial candidate back to
    # the boundary. "none" ("w/o Projection") replaces the binary search by one query
    # that pulls the candidate toward x_o by a fraction `contraction_step` of the current
    # distortion (x1.5 after success, /1.5 after failure).
    projection: str = "binary_search"
    contraction_step: float = 0.05

    def __post_init__(self) -> None:
        if not 0 < self.step_fraction <= 1:
            raise ValueError("step_fraction must be in (0, 1]")
        if self.estimation_samples < 2:
            raise ValueError("estimation_samples must be at least 2")
        if not 0 < self.estimation_probe_fraction < 1:
            raise ValueError("estimation_probe_fraction must be in (0, 1)")
        if self.max_invalid_candidate_retries < 0:
            raise ValueError("max_invalid_candidate_retries cannot be negative")
        if not 0 < self.relative_tolerance < 1:
            raise ValueError("relative_tolerance must be in (0, 1)")
        if not 0 < self.warm_start_margin < 1:
            raise ValueError("warm_start_margin must be in (0, 1)")
        if self.max_failed_rounds <= 0:
            raise ValueError("max_failed_rounds must be positive")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.clip_min >= self.clip_max:
            raise ValueError("invalid clipping interval")
        if self.projection not in {"binary_search", "none"}:
            raise ValueError("projection must be 'binary_search' or 'none'")
        if not 0 < self.contraction_step < 1:
            raise ValueError("contraction_step must be in (0, 1)")

    @classmethod
    def tsba_e(cls, **overrides) -> "TSBAParams":
        """Kept so existing callers and result labels ("tsba_e") still work."""
        return cls(**overrides)


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(x) - np.asarray(y)) ** 2)))


def project_to_boundary(
    clean: np.ndarray,
    adversarial: np.ndarray,
    clean_label: int,
    oracle: Callable[[np.ndarray], int],
    tolerance_rmse: float,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    on_adversarial: Callable[[np.ndarray], None] | None = None,
    *,
    verify_endpoints: bool = True,
    low: float = 0.0,
) -> np.ndarray:
    """Binary search between a clean-class and an adversarial point.

    With `verify_endpoints=True` both endpoints are queried first; TSBA passes False
    because both labels are already known. `low` is a blend factor already known to
    have the clean label.
    """
    clean = np.asarray(clean, dtype=np.float64)
    adversarial = np.asarray(adversarial, dtype=np.float64)
    if clean.shape != adversarial.shape:
        raise ValueError("clean and adversarial endpoints must have the same shape")
    if not 0.0 <= low < 1.0:
        raise ValueError("low must be in [0, 1)")
    if verify_endpoints:
        if oracle(clean) != clean_label:
            raise ValueError("clean endpoint no longer has its recorded class")
        if oracle(adversarial) == clean_label:
            raise ValueError("binary search endpoints do not bracket a decision boundary")
    if on_adversarial is not None:
        on_adversarial(adversarial)

    high = 1.0
    delta = adversarial - clean
    while rmse(clean + high * delta, clean + low * delta) > tolerance_rmse:
        middle = (low + high) / 2.0
        candidate = np.clip(clean + middle * delta, clip_min, clip_max)
        if oracle(candidate) == clean_label:
            low = middle
        else:
            high = middle
            if on_adversarial is not None:
                on_adversarial(candidate)
    return np.clip(clean + high * delta, clip_min, clip_max)


def run_tsba(
    clean: np.ndarray,
    initial_adversarial: np.ndarray,
    clean_label: int,
    oracle: CountingOracle,
    subspace: DCTSubspace,
    params: TSBAParams = TSBAParams(),
    seed: int = 0,
) -> dict:
    """Run TSBA from a shared, already-confirmed adversarial start.

    Returns the closest oracle-confirmed adversarial example found within the budget.
    """
    clean = np.asarray(clean, dtype=np.float64)
    current = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                      params.clip_min, params.clip_max)
    if current.shape != clean.shape:
        raise ValueError("initial adversarial image shape differs from clean image")
    history = [{"base_model_evaluations": oracle.counts.base_model_evaluations,
                "rmse": rmse(current, clean)}]
    best_distortion = rmse(current, clean)
    best_image = current.copy()

    def retain(candidate: np.ndarray) -> None:
        nonlocal best_distortion, best_image
        candidate_distortion = rmse(candidate, clean)
        if candidate_distortion < best_distortion:
            best_distortion = candidate_distortion
            best_image = np.asarray(candidate, dtype=np.float64).copy()
            history.append({
                "base_model_evaluations": oracle.counts.base_model_evaluations,
                "rmse": candidate_distortion,
            })

    def search_boundary(candidate: np.ndarray, current_distortion: float) -> np.ndarray:
        tolerance = params.relative_tolerance * current_distortion
        low = 0.0
        # The boundary along clean->candidate is usually near the current distortion;
        # test just inside it instead of starting from the clean image.
        guess = (current_distortion / rmse(candidate, clean)) * (1 - params.warm_start_margin)
        if 0.0 < guess < 1.0:
            probe = np.clip(clean + guess * (candidate - clean), params.clip_min, params.clip_max)
            if oracle(probe) == clean_label:
                low = guess
            else:  # already closer than the margin: search below the probe
                candidate = probe
        return project_to_boundary(
            clean, candidate, clean_label, oracle, tolerance,
            params.clip_min, params.clip_max, on_adversarial=retain,
            verify_endpoints=False, low=low,
        )

    def estimate_direction(source: np.ndarray, source_norm: float) -> np.ndarray:
        """Baseline-subtracted sign average of K probed subspace directions."""
        nonlocal estimation_queries
        radius = params.estimation_probe_fraction * source_norm
        probes = [subspace.sample_direction(rng, source)
                  for _ in range(params.estimation_samples)]
        signs = []
        for probe in probes:
            point = np.clip(current + radius * probe, params.clip_min, params.clip_max)
            estimation_queries += 1
            adversarial = oracle(point) != clean_label
            if adversarial:
                retain(point)
            signs.append(1.0 if adversarial else -1.0)
        signs = np.asarray(signs)
        if np.all(signs == signs[0]):
            weights = signs  # no contrast: use the mean direction with its sign
        else:
            weights = signs - signs.mean()  # baseline subtraction as in HSJA
        estimate = np.tensordot(weights, np.stack(probes), axes=1)
        norm = float(np.linalg.norm(estimate.ravel()))
        if norm <= 1e-12:
            return subspace.sample_direction(rng, source)
        # Probes are already orthogonal to the source; re-project for rounding
        # (skipped for the "w/o Tangent" ablation, whose subspace is not orthogonal).
        if getattr(subspace, "orthogonal", True):
            unit_source = source / source_norm
            estimate -= np.vdot(estimate, unit_source) * unit_source
        return estimate / np.linalg.norm(estimate.ravel())

    rng = np.random.default_rng(seed)
    contraction = params.contraction_step
    estimation_queries = 0
    failed_rounds = 0
    retries_used = 0
    clipping_fractions: list[float] = []
    max_clip_delta = 0.0
    reason = "query_budget"
    iteration = -1
    for iteration in range(params.max_iterations):
        source = current - clean
        source_norm = float(np.linalg.norm(source.ravel()))
        if source_norm == 0:
            reason = "zero_source_direction"
            break
        step = params.step_fraction * source_norm
        current_distortion = rmse(current, clean)
        accepted = False
        budget_hit = False
        try:
            direction = estimate_direction(source, source_norm)
        except QueryBudgetExceeded:
            reason = "query_budget"
            break

        for retry in range(params.max_invalid_candidate_retries + 1):
            if retry > 0:  # keep the estimated direction; halve the step
                retries_used += 1
                step *= 0.5
            raw_candidate = current + step * direction
            candidate = np.clip(raw_candidate, params.clip_min, params.clip_max)
            clip_delta = np.abs(candidate - raw_candidate)
            clipping_fractions.append(float(np.mean(clip_delta > 0.0)))
            max_clip_delta = max(max_clip_delta, float(np.max(clip_delta)))
            if params.projection == "none":
                # w/o Projection: one contraction step toward the clean image.
                offset = candidate - clean
                radius = source_norm * (1.0 - contraction)
                pulled = np.clip(clean + offset * (radius / np.linalg.norm(offset.ravel())),
                                 params.clip_min, params.clip_max)
                try:
                    pulled_label = oracle(pulled)
                except QueryBudgetExceeded:
                    reason = "query_budget"
                    budget_hit = True
                    break
                if pulled_label != clean_label:
                    retain(pulled)
                    current = pulled
                    accepted = True
                    contraction = min(contraction * 1.5, 0.5)
                history.append({"base_model_evaluations": oracle.counts.base_model_evaluations,
                                "rmse": rmse(current, clean)})
                if accepted:
                    break
                contraction = max(contraction / 1.5, 1e-4)
                continue
            try:
                candidate_label = oracle(candidate)
            except QueryBudgetExceeded:
                reason = "query_budget"
                budget_hit = True
                break
            history.append({"base_model_evaluations": oracle.counts.base_model_evaluations,
                            "rmse": rmse(current, clean)})
            if candidate_label == clean_label:
                continue
            try:
                projected = search_boundary(candidate, current_distortion)
            except QueryBudgetExceeded:
                reason = "query_budget"
                budget_hit = True
                break
            if rmse(projected, clean) < current_distortion:
                current = projected
                accepted = True
                break

        if budget_hit:
            break
        if not accepted:
            failed_rounds += 1
            reason = "retry_exhausted"
            if failed_rounds >= params.max_failed_rounds:
                break
        else:
            failed_rounds = 0
            reason = "iteration_limit"
        if iteration + 1 == params.max_iterations:
            reason = "iteration_limit"

    if best_distortion < rmse(current, clean):
        current = np.clip(best_image, params.clip_min, params.clip_max)
    counts = oracle.counts
    distortion = rmse(current, clean)
    return {
        "adversarial": current,
        "final_rmse": distortion,
        "success_by_rmse_threshold": {str(t): bool(distortion <= t) for t in (0.01, 0.05, 0.1)},
        "iterations": iteration + 1,
        "invalid_candidate_retries": retries_used,
        "mean_clipped_pixel_fraction": (sum(clipping_fractions) / len(clipping_fractions)
                                         if clipping_fractions else 0.0),
        "max_clipped_pixel_fraction": max(clipping_fractions, default=0.0),
        "max_clip_delta": max_clip_delta,
        "initialization_base_evaluations": counts.initialization_evaluations,
        "attack_base_evaluations": counts.base_model_evaluations - counts.initialization_evaluations,
        "total_base_evaluations": counts.base_model_evaluations,
        "oracle_calls": counts.oracle_calls,
        "query_curve": history,
        "stop_reason": reason,
        "estimation_base_evaluations": estimation_queries,
        "failure_reason": None if any(distortion <= t for t in (0.01, 0.05, 0.1)) else reason,
    }
