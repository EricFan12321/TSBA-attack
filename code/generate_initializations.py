"""Create one cached Gaussian starting point per target/image/seed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from experiment_readiness import validate as validate_config
from initialization import cache_key, find_initial_adversarial, save_cache
from query_oracle import CountingOracle
from experiment_runner import manifest_image_id


def load_symbol(spec: str):
    module, sep, name = spec.partition(":")
    if not sep:
        raise ValueError("factory must be module:function")
    return getattr(importlib.import_module(module), name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("experiment_config.json"))
    parser.add_argument("--dataset", choices=["imagenet", "cifar10"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-factory", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    missing = validate_config(config)
    if missing:
        raise SystemExit("Configuration is not ready; resolve: " + ", ".join(missing))
    target = load_symbol(args.model_factory)(args.target, args.device)
    predict, metadata, evals_per_call, load_example = target[:4]
    init_cfg = config["initialization"]
    initialization_budget = int(config["protocol"]["budgets"]["headline_base_model_evaluations_per_image"])
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    with args.manifest.open(newline="") as f:
        for row in csv.DictReader(f):
            image_id = manifest_image_id(row)
            key = cache_key(args.dataset, args.target, image_id, args.seed)
            if (args.cache_dir / f"{key}.npz").exists():
                continue                      # resume: already cached
            clean, clean_label = load_example(row, args.data_root)
            seed_material = f"{args.seed}\0{args.dataset}\0{args.target}\0{image_id}".encode()
            image_seed = int(hashlib.sha256(seed_material).hexdigest()[:8], 16)
            try:
                init_oracle = CountingOracle(predict, budget=initialization_budget,
                                             evaluations_per_call=int(evals_per_call))
                result = find_initial_adversarial(
                    np.asarray(clean, dtype=np.float32), int(clean_label), init_oracle,
                    seed=image_seed, initial_sigma=float(init_cfg["initial_sigma"]),
                    max_attempts=int(init_cfg["max_attempts"]),
                    evaluations_per_prediction=int(evals_per_call),
                )
                key = cache_key(args.dataset, args.target, image_id, args.seed)
                save_cache(args.cache_dir / f"{key}.npz", result, {
                    "dataset": args.dataset, "target": args.target, "image_id": image_id,
                    "seed": args.seed, "image_seed": image_seed,
                    "target_metadata": metadata,
                    "initial_sigma_setting": float(init_cfg["initial_sigma"]),
                    "sigma_used": result.sigma_used,
                    "attempts": result.attempts,
                    "base_evaluations": result.base_evaluations,
                    "config_sha256": config_hash,
                })
            except Exception as exc:
                failures.append({"image_id": image_id, "error": repr(exc)})
    (args.cache_dir / "initialization_failures.json").write_text(json.dumps(failures, indent=2))
    print(f"initialization failures: {len(failures)} of manifest; see initialization_failures.json")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
