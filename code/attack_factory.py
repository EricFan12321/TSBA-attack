"""Attack factory for experiment_runner.py (--attack-factory attack_factory:build_attack).

Every attack is called as
    attack(clean, clean_label, initial_adv, oracle, budget, seed, config) -> result dict
and runs through the shared CountingOracle, so the per-image query budget,
initialization cost and accounting are identical for all methods.

Baselines use the default settings recorded in experiment_config.json
(attacks.baseline_implementation.settings), which are the dataclass defaults in
baselines.py used by the smoke tests. TSBA uses the frozen calibrated values in
experiment_config.json["tsba"] (with optional per-dataset values in
tsba.per_dataset.<imagenet|cifar10>).

Names
  main comparison : tsba, boundary_attack, hsja, qeba, geoda, surfree, triangle_attack
  ablation (Tab. 4): tsba_no_projection, tsba_no_tangent, tsba_no_subspace, tsba_dct56
"""
from __future__ import annotations

from baselines import (BoundaryAttackParams, GeoDAParams, HSJAParams, QEBAParams,
                       SurFreeParams, TriangleParams, run_boundary_attack, run_geoda,
                       run_hsja, run_qeba, run_surfree, run_triangle)
from subspace import DCTSubspace, FullSpaceGaussian
from tsba import TSBAParams, run_tsba

MAIN_ATTACKS = ("tsba", "boundary_attack", "hsja", "qeba", "geoda", "surfree", "triangle_attack")
ABLATIONS = ("tsba_no_projection", "tsba_no_tangent", "tsba_no_subspace", "tsba_dct56")
LABELS = {"tsba": "TSBA", "boundary_attack": "Boundary Attack", "hsja": "HSJA",
          "qeba": "QEBA", "geoda": "GeoDA", "surfree": "SurFree",
          "triangle_attack": "Triangle Attack", "tsba_no_projection": "w/o Projection",
          "tsba_no_tangent": "w/o Tangent", "tsba_no_subspace": "w/o Subspace",
          "tsba_dct56": "56 × 56 DCT block"}

_BASELINES = {
    "boundary_attack": (run_boundary_attack, BoundaryAttackParams),
    "hsja": (run_hsja, HSJAParams),
    "qeba": (run_qeba, QEBAParams),
    "geoda": (run_geoda, GeoDAParams),
    "surfree": (run_surfree, SurFreeParams),
    "triangle_attack": (run_triangle, TriangleParams),
}
_TSBA_FIELDS = ("step_fraction", "estimation_samples", "estimation_probe_fraction",
                "relative_tolerance", "warm_start_margin", "max_invalid_candidate_retries",
                "max_failed_rounds")


def _dataset_of(clean) -> str:
    return "cifar10" if clean.shape[-1] == 32 else "imagenet"


def tsba_settings(config: dict, dataset: str) -> tuple[TSBAParams, float]:
    cfg = dict(config["tsba"])
    cfg.update((cfg.get("per_dataset") or {}).get(dataset) or {})
    values = {k: cfg[k] for k in _TSBA_FIELDS}
    if any(v is None for v in values.values()):
        raise RuntimeError("TSBA settings are not frozen in experiment_config.json")
    max_iter = (cfg.get("provisional_values_manuscript_table2") or {}).get("max_iterations", 10000)
    params = TSBAParams(**values, max_iterations=int(max_iter))
    return params, float(cfg.get("dct_ratio", 0.25))


def _baseline_params(name: str, config: dict):
    _, cls = _BASELINES[name]
    if name == "qeba":
        return cls(subspace="dct")   # QEBA-F, as in the smoke tests and Table 2
    return cls()                     # dataclass defaults = smoke-test settings


def build_attack(name: str):
    if name in _BASELINES:
        run, _ = _BASELINES[name]

        def attack(clean, clean_label, initial_adv, oracle, budget, seed, config):
            params = _baseline_params(name, config)
            result = run(clean, initial_adv, clean_label, oracle, params, seed)
            result["attack_settings"] = dict(params.__dict__)
            return result
        return attack

    if name == "tsba" or name in ABLATIONS:
        def attack(clean, clean_label, initial_adv, oracle, budget, seed, config):
            dataset = _dataset_of(clean)
            params, ratio = tsba_settings(config, dataset)
            channels, height, width = clean.shape
            if name == "tsba_no_projection":
                params = TSBAParams(**{**params.__dict__, "projection": "none"})
            if name == "tsba_no_subspace":
                subspace = FullSpaceGaussian(height, width, channels)
            else:
                if name == "tsba_dct56":
                    ratio = 0.25               # 56x56 on ImageNet (m = 9,408); the
                                               # calibrated full method uses 28x28
                subspace = DCTSubspace.from_ratio(height, width, channels, ratio=ratio,
                                                  orthogonal=(name != "tsba_no_tangent"))
            result = run_tsba(clean, initial_adv, clean_label, oracle, subspace, params, seed)
            result["attack_settings"] = {**params.__dict__, "dct_ratio": ratio,
                                         "subspace": type(subspace).__name__}
            return result
        return attack

    raise ValueError(f"unknown attack {name!r}; expected {MAIN_ATTACKS + ABLATIONS}")
