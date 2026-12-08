"""Decision-based baseline attacks (Boundary Attack, HSJA) for smoke comparisons.

Both attacks are untargeted, label-only, and use the same `CountingOracle`,
shared adversarial initialization, and [clip_min, clip_max] box as TSBA.

* Boundary Attack follows the Foolbox 3 update rule (Brendel et al., ICLR 2018):
  an orthogonal (spherical) step plus a step toward the clean image, with both
  candidates queried every step and step sizes adapted from success rates.
* HSJA follows the authors' official l2 implementation (Chen et al., IEEE S&P
  2020): boundary binary search, Monte Carlo gradient-direction estimate,
  geometric step-size search, and re-projection to the boundary.

These are re-implementations for harness checks, not the reference code.
Each attack returns the closest image that the oracle confirmed adversarial.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from query_oracle import CountingOracle, QueryBudgetExceeded


def _rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(x) - np.asarray(y)) ** 2)))


class _Tracker:
    """Query through the oracle and keep the closest confirmed adversarial."""

    def __init__(self, clean, clean_label, oracle: CountingOracle, start):
        self.clean = clean
        self.clean_label = clean_label
        self.oracle = oracle
        self.best = start.copy()
        self.best_rmse = _rmse(start, clean)
        self.curve = [{"base_model_evaluations": oracle.counts.base_model_evaluations,
                       "rmse": self.best_rmse}]

    def is_adversarial(self, image: np.ndarray) -> bool:
        adversarial = self.oracle(image.astype(np.float32)) != self.clean_label
        if adversarial:
            distortion = _rmse(image, self.clean)
            if distortion < self.best_rmse:
                self.best, self.best_rmse = image.copy(), distortion
                self.curve.append({
                    "base_model_evaluations": self.oracle.counts.base_model_evaluations,
                    "rmse": distortion,
                })
        return adversarial

    def result(self, **extra) -> dict:
        counts = self.oracle.counts
        return {
            "adversarial": self.best,
            "final_rmse": self.best_rmse,
            "success_by_rmse_threshold": {str(t): bool(self.best_rmse <= t)
                                          for t in (0.01, 0.05, 0.1)},
            "initialization_base_evaluations": counts.initialization_evaluations,
            "attack_base_evaluations": counts.base_model_evaluations
                                       - counts.initialization_evaluations,
            "total_base_evaluations": counts.base_model_evaluations,
            "oracle_calls": counts.oracle_calls,
            "query_curve": self.curve,
            **extra,
        }


def _check_start(clean, start, clean_label, tracker):
    if start.shape != clean.shape:
        raise ValueError("initial adversarial image shape differs from clean image")
    if not tracker.is_adversarial(start):
        raise ValueError("initial point is not adversarial for this target")


# --------------------------------------------------------------------------
# Boundary Attack
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BoundaryAttackParams:
    spherical_step: float = 1e-2
    source_step: float = 1e-2
    step_adaptation: float = 1.5
    update_stats_every_k: int = 10
    spherical_window: int = 100
    step_window: int = 30
    max_steps: int = 25_000
    clip_min: float = 0.0
    clip_max: float = 1.0


def run_boundary_attack(clean, initial_adversarial, clean_label,
                        oracle: CountingOracle, params: BoundaryAttackParams,
                        seed: int) -> dict:
    clean = np.asarray(clean, dtype=np.float64)
    current = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                      params.clip_min, params.clip_max)
    tracker = _Tracker(clean, clean_label, oracle, current)
    rng = np.random.default_rng(seed)
    spherical_step, source_step = params.spherical_step, params.source_step
    spherical_stats = deque(maxlen=params.spherical_window)
    step_stats = deque(maxlen=params.step_window)
    accepted_steps = 0
    step = 0
    reason = "step_limit"
    try:
        _check_start(clean, current, clean_label, tracker)
        for step in range(1, params.max_steps + 1):
            # Draw proposal (Foolbox 3 `draw_proposals`, l2, one image).
            unnormalized_source = clean - current
            source_norm = float(np.linalg.norm(unnormalized_source))
            if source_norm == 0:
                reason = "zero_source_direction"
                break
            source_direction = unnormalized_source / source_norm
            perturbation = rng.standard_normal(clean.shape)
            perturbation -= np.vdot(perturbation, source_direction) * source_direction
            perturbation *= spherical_step * source_norm / np.linalg.norm(perturbation)
            scale = 1.0 / np.sqrt(spherical_step ** 2 + 1.0)
            spherical = np.clip(clean + scale * (perturbation - unnormalized_source),
                                params.clip_min, params.clip_max)
            new_source = clean - spherical
            new_source_norm = float(np.linalg.norm(new_source))
            length = source_step * source_norm + new_source_norm - source_norm
            length = max(0.0, length) / max(new_source_norm, 1e-12)
            candidate = np.clip(spherical + length * new_source,
                                params.clip_min, params.clip_max)

            spherical_adv = tracker.is_adversarial(spherical)
            candidate_adv = tracker.is_adversarial(candidate)
            spherical_stats.append(spherical_adv)
            step_stats.append(candidate_adv)
            if candidate_adv and _rmse(candidate, clean) < _rmse(current, clean):
                current = candidate
                accepted_steps += 1

            if step % params.update_stats_every_k == 0:
                if len(spherical_stats) == spherical_stats.maxlen:
                    p = float(np.mean(spherical_stats))
                    if p > 0.5:
                        spherical_step *= params.step_adaptation
                        source_step *= params.step_adaptation
                    elif p < 0.2:
                        spherical_step /= params.step_adaptation
                        source_step /= params.step_adaptation
                    if p > 0.5 or p < 0.2:
                        spherical_stats.clear()
                if len(step_stats) == step_stats.maxlen:
                    p = float(np.mean(step_stats))
                    if p > 0.5:
                        source_step *= params.step_adaptation
                    elif p < 0.2:
                        source_step /= params.step_adaptation
                    if p > 0.5 or p < 0.2:
                        step_stats.clear()
    except QueryBudgetExceeded:
        reason = "query_budget"
    return tracker.result(
        attack="boundary_attack", stop_reason=reason, steps=step,
        accepted_steps=accepted_steps, final_spherical_step=spherical_step,
        final_source_step=source_step,
    )


# --------------------------------------------------------------------------
# HopSkipJumpAttack (l2)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class HSJAParams:
    gamma: float = 1.0
    init_num_evals: int = 100
    max_num_evals: int = 10_000
    max_iterations: int = 64
    clip_min: float = 0.0
    clip_max: float = 1.0


def run_hsja(clean, initial_adversarial, clean_label, oracle: CountingOracle,
             params: HSJAParams, seed: int) -> dict:
    clean = np.asarray(clean, dtype=np.float64)
    perturbed = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                        params.clip_min, params.clip_max)
    tracker = _Tracker(clean, clean_label, oracle, perturbed)
    rng = np.random.default_rng(seed)
    dimension = clean.size
    theta = params.gamma / (np.sqrt(dimension) * dimension)  # official l2 setting

    def binary_search(adversarial):
        # Official `binary_search_batch` for one l2 point: blend toward clean.
        low, high = 0.0, 1.0
        while (high - low) / theta > 1:
            middle = (high + low) / 2.0
            blended = (1 - middle) * clean + middle * adversarial
            if tracker.is_adversarial(blended):
                high = middle
            else:
                low = middle
        return (1 - high) * clean + high * adversarial

    def approximate_gradient(sample, num_evals, delta):
        noise = rng.standard_normal((num_evals,) + clean.shape)
        noise /= np.sqrt(np.sum(noise ** 2, axis=tuple(range(1, noise.ndim)), keepdims=True))
        perturbed_batch = np.clip(sample + delta * noise, params.clip_min, params.clip_max)
        noise = (perturbed_batch - sample) / delta
        decisions = np.array([tracker.is_adversarial(x) for x in perturbed_batch],
                             dtype=np.float64)
        fval = 2.0 * decisions - 1.0
        if np.mean(fval) == 1.0:
            gradient = np.mean(noise, axis=0)
        elif np.mean(fval) == -1.0:
            gradient = -np.mean(noise, axis=0)
        else:
            fval -= np.mean(fval)
            gradient = np.mean(fval.reshape((-1,) + (1,) * clean.ndim) * noise, axis=0)
        return gradient / max(np.linalg.norm(gradient), 1e-12)

    iteration = 0
    reason = "iteration_limit"
    try:
        _check_start(clean, perturbed, clean_label, tracker)
        perturbed = binary_search(perturbed)
        distance = float(np.linalg.norm(perturbed - clean))
        for iteration in range(1, params.max_iterations + 1):
            if iteration == 1:
                delta = 0.1 * (params.clip_max - params.clip_min)
            else:
                delta = np.sqrt(dimension) * theta * distance
            num_evals = int(min(params.init_num_evals * np.sqrt(iteration),
                                params.max_num_evals))
            update = approximate_gradient(perturbed, num_evals, delta)
            # Geometric progression for the step size.
            epsilon = distance / np.sqrt(iteration)
            while True:
                proposal = np.clip(perturbed + epsilon * update,
                                   params.clip_min, params.clip_max)
                if tracker.is_adversarial(proposal):
                    break
                epsilon /= 2.0
            perturbed = binary_search(proposal)
            distance = float(np.linalg.norm(perturbed - clean))
    except QueryBudgetExceeded:
        reason = "query_budget"
    return tracker.result(attack="hsja", stop_reason=reason, iterations=iteration,
                          theta=theta)


# --------------------------------------------------------------------------
# Shared helpers for the subspace baselines
# --------------------------------------------------------------------------

from scipy.fft import dctn as _dctn, idctn as _idctn  # noqa: E402

# Channel std of the torchvision ImageNet normalization. GeoDA's official code
# works in normalized space; we keep inputs in [0, 1] and convert its constants.
_IMAGENET_STD = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)


def _dct2(x):
    return _dctn(x, axes=(-2, -1), norm="ortho")


def _idct2(x):
    return _idctn(x, axes=(-2, -1), norm="ortho")


def _hsja_style_binary_search(tracker, clean, adversarial, theta):
    """Blend toward the clean image until (high - low) <= theta (HSJA/QEBA l2)."""
    low, high = 0.0, 1.0
    while (high - low) / theta > 1:
        middle = (high + low) / 2.0
        if tracker.is_adversarial((1 - middle) * clean + middle * adversarial):
            high = middle
        else:
            low = middle
    return (1 - high) * clean + high * adversarial


# --------------------------------------------------------------------------
# QEBA (Li et al., CVPR 2020) - official AI-secure/QEBA `BAPP_custom`
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class QEBAParams:
    subspace: str = "dct"          # "dct" = QEBA-F, "resize" = QEBA-S
    reduction_factor: int = 4      # r = 4 -> 9,408-dim subspace on 224x224x3
    gamma: float = 0.01            # theta = gamma / sqrt(d) (official l2 setting)
    init_num_evals: int = 100      # official ImageNet: initN = maxN = 100
    max_num_evals: int = 100
    max_iterations: int = 10_000
    clip_min: float = 0.0
    clip_max: float = 1.0


def _qeba_sample(rng, shape, params: QEBAParams, n):
    channels, height, width = shape
    h, w = int(height / params.reduction_factor), int(width / params.reduction_factor)
    samples = np.empty((n,) + tuple(shape))
    for k in range(n):
        if params.subspace == "dct":
            # Official DCTGenerator: a random orthogonal h x w block per channel
            # in the low-frequency corner, mapped back with the inverse DCT.
            signal = np.zeros(shape)
            for c in range(channels):
                q, _ = np.linalg.qr(rng.standard_normal((h, w)), mode="complete")
                signal[c, :h, :w] = q[:h, :w]
            samples[k] = _idct2(signal)
        else:
            # Official ResizeGenerator: low-resolution Gaussian noise upsampled
            # bilinearly to the image size.
            small = rng.standard_normal((channels, h, w))
            samples[k] = _bilinear_resize(small, height, width)
    return samples


def _bilinear_resize(small, height, width):
    channels, h, w = small.shape
    ys = np.clip((np.arange(height) + 0.5) * h / height - 0.5, 0, h - 1)
    xs = np.clip((np.arange(width) + 0.5) * w / width - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = small[:, y0][:, :, x0] * (1 - wx) + small[:, y0][:, :, x1] * wx
    bottom = small[:, y1][:, :, x0] * (1 - wx) + small[:, y1][:, :, x1] * wx
    return top * (1 - wy) + bottom * wy


def run_qeba(clean, initial_adversarial, clean_label, oracle: CountingOracle,
             params: QEBAParams, seed: int) -> dict:
    clean = np.asarray(clean, dtype=np.float64)
    perturbed = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                        params.clip_min, params.clip_max)
    tracker = _Tracker(clean, clean_label, oracle, perturbed)
    rng = np.random.default_rng(seed)
    dimension = clean.size
    theta = params.gamma / np.sqrt(dimension)
    iteration = 0
    reason = "iteration_limit"
    try:
        _check_start(clean, perturbed, clean_label, tracker)
        perturbed = _hsja_style_binary_search(tracker, clean, perturbed, theta)
        distance = float(np.linalg.norm(perturbed - clean))
        for iteration in range(1, params.max_iterations + 1):
            delta = (0.1 * (params.clip_max - params.clip_min) if iteration == 1
                     else np.sqrt(dimension) * theta * distance)
            num_evals = int(min(params.init_num_evals * np.sqrt(iteration),
                                params.max_num_evals))
            noise = _qeba_sample(rng, clean.shape, params, num_evals)
            noise /= np.sqrt(np.sum(noise ** 2, axis=(1, 2, 3), keepdims=True))
            probes = np.clip(perturbed + delta * noise, params.clip_min, params.clip_max)
            noise = (probes - perturbed) / delta
            fval = np.array([1.0 if tracker.is_adversarial(p) else -1.0 for p in probes])
            vals = fval if abs(np.mean(fval)) == 1.0 else fval - np.mean(fval)
            gradient = np.mean(vals.reshape(-1, 1, 1, 1) * noise, axis=0)
            gradient /= max(np.linalg.norm(gradient), 1e-12)
            epsilon = distance / np.sqrt(iteration)  # geometric progression
            while True:
                proposal = np.clip(perturbed + epsilon * gradient,
                                   params.clip_min, params.clip_max)
                if tracker.is_adversarial(proposal):
                    break
                epsilon /= 2.0
            perturbed = _hsja_style_binary_search(tracker, clean, proposal, theta)
            distance = float(np.linalg.norm(perturbed - clean))
    except QueryBudgetExceeded:
        reason = "query_budget"
    name = "qeba_f" if params.subspace == "dct" else "qeba_s"
    return tracker.result(attack=name, stop_reason=reason, iterations=iteration, theta=theta)


# --------------------------------------------------------------------------
# GeoDA (Rahmati et al., CVPR 2020) - official thisisalirah/GeoDA, l2, subspace
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GeoDAParams:
    sub_dim_ratio: float = 75 / 224   # official sub_dim = 75 on 224x224
    sigma: float = 0.0002             # probe scale (normalized space, official)
    tol: float = 0.0001               # binary-search l2 tolerance (normalized space)
    mu: float = 0.6                   # query-allocation ratio (official)
    boundary_step: float = 5.0        # go_to_boundary epsilon (official)
    max_boundary_steps: int = 100
    clip_min: float = 0.0
    clip_max: float = 1.0


def _geoda_query_schedule(total, iterations, mu):
    """Official `opt_query_iteration` (recursive) and its caller's two passes."""
    def opt(nq, t):
        coefs = [mu ** (-2 * i / 3) for i in range(t)]
        q = [round(nq * c / sum(coefs)) for c in coefs]
        if q[0] > 80:
            return opt(nq, t + 1)
        if q[0] < 50 and t > 1:
            return opt(nq, t - 1)
        return q, t

    q, t = opt(int(total - iterations * 25), iterations)
    q, t = opt(int(total - t * 25), iterations)
    return q


def run_geoda(clean, initial_adversarial, clean_label, oracle: CountingOracle,
              params: GeoDAParams, seed: int) -> dict:
    clean = np.asarray(clean, dtype=np.float64)
    start = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                    params.clip_min, params.clip_max)
    tracker = _Tracker(clean, clean_label, oracle, start)
    rng = np.random.default_rng(seed)
    std = _IMAGENET_STD if clean.shape[0] == 3 else np.ones((clean.shape[0], 1, 1))
    channels, height, width = clean.shape
    sub = max(1, int(round(height * params.sub_dim_ratio)))

    def normalized_norm(v):
        return float(np.linalg.norm(v / std))

    def bin_search(adversarial):
        cln, adv = clean, adversarial
        while True:
            middle = (cln + adv) / 2.0
            if tracker.is_adversarial(middle):
                adv = middle
            else:
                cln = middle
            if normalized_norm(adv - cln) < params.tol:
                return adv

    def sub_noise(n):
        signal = np.zeros((n, channels, height, width))
        signal[:, :, :sub, :sub] = rng.standard_normal((n, channels, sub, sub))
        return _idct2(signal)

    budget = oracle.budget - oracle.counts.base_model_evaluations
    schedule = _geoda_query_schedule(budget, max(1, round(budget / 500)), params.mu)
    iteration = 0
    reason = "schedule_complete"
    try:
        _check_start(clean, start, clean_label, tracker)
        boundary = bin_search(start)
        gradient = np.zeros_like(clean)
        for iteration, q in enumerate(schedule, start=1):
            noise = sub_noise(q)  # normalized-space noise
            signs = []
            for v in noise:
                probe = np.clip(boundary + std * params.sigma * v,
                                params.clip_min, params.clip_max)
                signs.append(1.0 if not tracker.is_adversarial(probe) else -1.0)
            estimate = -np.mean(np.asarray(signs).reshape(-1, 1, 1, 1) * noise, axis=0)
            gradient = gradient + estimate  # official: estimates accumulate
            # go_to_boundary: walk from the clean image along the normal. The
            # official loop first queries the clean image itself (one query).
            found = None
            tracker.is_adversarial(clean)
            for k in range(1, params.max_boundary_steps + 1):
                candidate = np.clip(clean + std * (k * params.boundary_step * gradient),
                                    params.clip_min, params.clip_max)
                if tracker.is_adversarial(candidate):
                    found = candidate
                    break
            if found is None:
                continue  # official prints 'failed' and keeps the last boundary point
            boundary = bin_search(found)
    except QueryBudgetExceeded:
        reason = "query_budget"
    return tracker.result(attack="geoda", stop_reason=reason, iterations=iteration,
                          query_schedule=schedule, sub_dim=sub)


# --------------------------------------------------------------------------
# SurFree (Maho et al., CVPR 2021) - official t-maho/SurFree, config_example.json
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SurFreeParams:
    bs_gamma: float = 0.01
    bs_max_iteration: int = 10
    theta_max: float = 30.0          # degrees
    n_ortho: int = 10
    rho: float = 0.98
    T: int = 1
    frequency_range: tuple = (0.0, 0.5)   # zig-zag share of DCT coefficients kept
    with_alpha_line_search: bool = True
    max_steps: int = 100_000
    clip_min: float = 0.0
    clip_max: float = 1.0


def _zigzag_mask(height, width, frequency_range):
    total = height * width
    keep = int(total * min(1, frequency_range[1]))
    skip = int(total * max(0, frequency_range[0]))
    mask = np.zeros((height, width))
    s = 0
    while keep > 0:
        for i in range(min(s + 1, height)):
            for j in range(min(s + 1, width)):
                if i + j == s:
                    if skip > 0:
                        skip -= 1
                        continue
                    if s % 2:
                        mask[i, j] = 1
                    else:
                        mask[j, i] = 1
                    keep -= 1
                    if keep == 0:
                        return mask
        s += 1
    return mask


def run_surfree(clean, initial_adversarial, clean_label, oracle: CountingOracle,
                params: SurFreeParams, seed: int) -> dict:
    clean = np.asarray(clean, dtype=np.float64)
    start = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                    params.clip_min, params.clip_max)
    tracker = _Tracker(clean, clean_label, oracle, start)
    rng = np.random.default_rng(seed)
    d = clean.size
    # Basis (official 'dct', 'full', function 'constant', beta 0): DCT coefficients
    # of the clean image inside the zig-zag mask, set to 1 where non-zero.
    mask = _zigzag_mask(clean.shape[-2], clean.shape[-1], params.frequency_range)
    dcts = (np.abs(_dct2(clean) * mask) > 0).astype(np.float64)

    def adversarial(x):
        return tracker.is_adversarial(np.clip(x, params.clip_min, params.clip_max))

    def binary_search(perturbed):
        # Official `_binary_search(boost=True)`.
        boost = 0.2 * clean + 0.8 * perturbed
        if adversarial(boost):
            originals, perturbed = clean, boost
        else:
            originals = boost
        low, high, iteration = 0.0, 1.0, 0
        threshold = params.bs_gamma / (d * np.sqrt(d))
        while high - low > threshold and iteration < params.bs_max_iteration:
            iteration += 1
            middle = (low + high) / 2
            if adversarial((1 - middle) * originals + middle * perturbed):
                high = middle
            else:
                low = middle
        return (1 - high) * originals + high * perturbed

    def new_direction(ortho):
        probs = rng.integers(-1, 2, size=clean.shape)
        v = _idct2(dcts * probs)
        for u in ortho:  # official single-pass Gram-Schmidt
            v = v - np.vdot(v, u) * u
        return v / np.linalg.norm(v)

    best = start
    theta_max = params.theta_max
    step = 0
    reason = "step_limit"
    try:
        _check_start(clean, start, clean_label, tracker)
        best = binary_search(start)
        first = (best - clean) / np.linalg.norm(best - clean)
        ortho = [first]
        for step in range(1, params.max_steps + 1):
            distance = float(np.linalg.norm(best - clean))
            direction_1 = (best - clean) / distance

            def evolve(theta_deg, d2):
                t = np.deg2rad(theta_deg)
                return np.clip(clean + np.cos(t) * distance
                               * (np.cos(t) * direction_1 + np.sin(t) * d2),
                               params.clip_min, params.clip_max)

            epsilon = 0.0
            while epsilon == 0.0:
                direction_2 = new_direction(ortho)
                ortho = [ortho[0]] + ortho[1:][-(params.n_ortho - 1):] + [direction_2] \
                    if params.n_ortho > 1 else [ortho[0], direction_2]
                coefficients = []
                for i in range(params.T):
                    c = 1 - i / params.T
                    coefficients += [c, -c]
                for c in coefficients:
                    if adversarial(evolve(c * theta_max, direction_2)):
                        epsilon = c * theta_max
                        break
                if epsilon == 0.0:
                    theta_max *= params.rho
                else:
                    theta_max /= params.rho
            if params.with_alpha_line_search:
                epsilon = _surfree_alpha_search(epsilon, theta_max, params,
                                                lambda t: evolve(t, direction_2),
                                                adversarial)
            candidate = evolve(epsilon, direction_2)
            if np.linalg.norm(candidate - clean) < distance:
                best = candidate
        else:
            reason = "step_limit"
    except QueryBudgetExceeded:
        reason = "query_budget"
    return tracker.result(attack="surfree", stop_reason=reason, steps=step,
                          final_theta_max=theta_max)


def _surfree_alpha_search(lower, theta_max, params, evolve, adversarial):
    """Official `_alpha_binary_search` for one image."""
    def alpha(theta):
        return 1 - np.cos(np.deg2rad(theta))

    check_opposite = lower > 0
    if abs(lower) != theta_max:
        upper = lower + np.sign(lower) * theta_max / params.T
    else:
        upper = 0.0
        while True:  # find an upper (non-adversarial) angle
            new_upper = min(lower + np.sign(lower) * theta_max / params.T, 180.0)
            if adversarial(evolve(new_upper)):
                lower = new_upper
            else:
                upper = new_upper
                break
    step = 0
    over_gamma = abs(alpha(upper) - alpha(lower)) > params.bs_gamma
    while step < params.bs_max_iteration and over_gamma:
        middle = (upper + lower) / 2
        is_adv = middle != 0 and adversarial(evolve(middle))
        is_adv_opp = bool(check_opposite) and adversarial(evolve(-middle))
        if is_adv:
            lower = middle
        elif check_opposite and is_adv_opp:
            lower, upper = -middle, -upper
        if abs(lower) != abs(middle):
            upper = middle
        check_opposite = check_opposite and is_adv_opp and lower > 0
        over_gamma = abs(alpha(upper) - alpha(lower)) > params.bs_gamma
        step += 1
    return lower


# --------------------------------------------------------------------------
# Triangle Attack (Wang et al., ECCV 2022) - official xiaosen-wang/TA defaults
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TriangleParams:
    ratio_mask: float = 0.1
    dim_num: int = 1
    max_iter_num_in_2d: int = 2
    init_alpha: float = np.pi / 2
    plus_learning_rate: float = 0.1
    minus_learning_rate: float = 0.005
    half_range: float = 0.1
    init_search_steps: int = 50     # official LinearSearchBlendedUniformNoise(steps=50)
    clip_min: float = 0.0
    clip_max: float = 1.0


def run_triangle(clean, initial_adversarial, clean_label, oracle: CountingOracle,
                 params: TriangleParams, seed: int) -> dict:
    clean = np.asarray(clean, dtype=np.float64)
    start = np.clip(np.asarray(initial_adversarial, dtype=np.float64),
                    params.clip_min, params.clip_max)
    tracker = _Tracker(clean, clean_label, oracle, start)
    rng = np.random.default_rng(seed)
    channels, height, width = clean.shape
    size_mask = max(1, int(height * params.ratio_mask))
    upper_alpha = np.pi / 2 + params.half_range
    lower_alpha = np.pi / 2 - params.half_range
    alpha = params.init_alpha
    x_o = _dct2(clean)

    def query(coefficients):
        x = np.clip(_idct2(coefficients), params.clip_min, params.clip_max)
        return x, tracker.is_adversarial(x)

    def point(x_o_, d, u1, u2, theta, flag):
        return x_o_ + d * (u1 * np.cos(theta) + flag * u2 * np.sin(theta)) \
            / np.sin(alpha) * np.sin(alpha + theta)

    x_adv = start
    iterations = 0
    reason = "query_budget"
    try:
        _check_start(clean, start, clean_label, tracker)
        # TA's own initialization step, applied along the shared starting point:
        # linear search of blends toward the clean image, first adversarial kept.
        for eps in np.linspace(0, 1, params.init_search_steps + 1)[1:]:
            blend = (1 - eps) * clean + eps * start
            if tracker.is_adversarial(blend):
                x_adv = blend
                break
        while True:
            iterations += 1
            x_adv_dct = _dct2(x_adv)
            diff = x_adv_dct - x_o
            d = float(np.linalg.norm(diff))
            u1 = diff / d
            # get_orthogonal_1d_in_subspace (low-frequency corner, dim_num per channel)
            mask = np.zeros(clean.shape)
            for c in range(channels):
                picks = rng.choice(size_mask * size_mask, size=params.dim_num, replace=False)
                mask[c, picks // size_mask, picks % size_mask] = 1
            mask *= rng.standard_normal(clean.shape)
            orthogonal = mask - (np.vdot(diff, mask) / np.vdot(diff, diff)) * diff
            u2 = orthogonal / np.linalg.norm(orthogonal)

            # get_x_hat_in_2d
            right_theta = np.pi - alpha
            theta = max(np.pi - 2 * alpha, 0) + min(np.pi / 16, alpha / 2)
            x, ok = query(point(x_o, d, u1, u2, theta, 1))
            flag = 1
            if not ok:
                alpha = max(lower_alpha, alpha - params.minus_learning_rate)
                theta = max(theta, np.pi - 2 * alpha + np.pi / 64)
                x, ok = query(point(x_o, d, u1, u2, theta, -1))
                flag = -1
                if not ok:
                    alpha = max(lower_alpha, alpha - params.minus_learning_rate)
                    continue
            x_adv, left_theta = x, theta
            theta = (left_theta + right_theta) / 2
            improved = False
            for _ in range(params.max_iter_num_in_2d):
                x, ok = query(point(x_o, d, u1, u2, theta, flag))
                if ok:
                    x_adv = x
                    alpha += params.plus_learning_rate
                    improved = True
                    break
                alpha = max(lower_alpha, alpha - params.minus_learning_rate)
                theta = max(theta, np.pi - 2 * alpha + np.pi / 64)
                flag = -flag
                x, ok = query(point(x_o, d, u1, u2, theta, flag))
                if ok:
                    x_adv = x
                    alpha = min(upper_alpha, alpha + params.plus_learning_rate)
                    improved = True
                    break
                alpha = max(lower_alpha, alpha - params.minus_learning_rate)
                left_theta = max(np.pi - 2 * alpha, 0) + min(np.pi / 16, alpha / 2)
                right_theta = theta
                theta = (left_theta + right_theta) / 2
            if not improved:
                alpha = min(upper_alpha, alpha + params.plus_learning_rate)
    except QueryBudgetExceeded:
        reason = "query_budget"
    return tracker.result(attack="triangle", stop_reason=reason, iterations=iterations,
                          final_alpha=alpha)
