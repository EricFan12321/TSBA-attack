"""Plugin runner for attacks using a shared per-image query oracle.

Model factory contract: `build_target(target_name, device)` returns
`(predict_one, metadata, base_evaluations_per_query, load_example[, predict_batch])`.
`predict_batch` accepts a list of CHW float32 arrays and returns one class ID each.
Attack factory contract: `run_attack(clean, clean_label, initial_adv, oracle,
budget, seed, config)` returns per-image metrics and an adversarial image.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from query_oracle import CountingOracle, DynamicBatchPredictor, QueryBudgetExceeded
from metrics import l2_distance, rmse
from experiment_readiness import validate as validate_config
from initialization import cache_key, load_cache


def import_symbol(spec: str):
    module_name, sep, name = spec.partition(":")
    if not sep:
        raise ValueError("entry point must be module:attribute")
    return getattr(importlib.import_module(module_name), name)


def manifest_image_id(row: dict) -> str:
    """Stable image identifier shared by the runner and the initialization cache."""
    for key in ("filename", "dataset_index", "test_index", "rank"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    raise KeyError("manifest row has no image identifier column")


def queries_to_threshold(curve: list[dict], threshold: float) -> int | None:
    """First confirmed query count at which the best RMSE is <= threshold."""
    return next((int(p["base_model_evaluations"]) for p in curve
                 if float(p["rmse"]) <= threshold), None)


def digest_json(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def run(args) -> int:
    config = json.loads(args.config.read_text())
    missing = validate_config(config)
    if missing:
        raise SystemExit(
            "Configuration is not ready; refusing to launch an experiment. "
            "Resolve: " + ", ".join(missing)
        )
    if args.attack_revision in (None, "", "unrecorded"):
        raise SystemExit("Pin the attack source revision before running a benchmark.")
    allowed_budgets = {
        int(config["protocol"]["budgets"]["headline_base_model_evaluations_per_image"]),
        int(config["protocol"]["budgets"]["curve_max_base_model_evaluations_per_image"]),
    }
    if args.budget not in allowed_budgets:
        raise SystemExit(f"Use a configured budget: {sorted(allowed_budgets)}")
    curve_targets = set(config["protocol"]["budgets"]["curve_targets"])
    if (args.budget > int(config["protocol"]["budgets"]["headline_base_model_evaluations_per_image"])
            and args.target not in curve_targets):
        raise SystemExit(f"budgets above the headline budget are limited to {sorted(curve_targets)}")
    if not args.model_factory or not args.attack_factory:
        raise SystemExit("Set --model-factory and --attack-factory to pinned adapter entry points.")
    model_builder = import_symbol(args.model_factory)
    attack_builder = import_symbol(args.attack_factory)
    target = model_builder(args.target, args.device)
    predict_one = target[0]
    target_metadata = target[1]
    evals_per_call = int(target[2])
    batch_predict = target[4] if len(target) > 4 else None
    workers = args.workers or int(config["execution"]["image_workers"])
    max_batch_size = args.max_batch_size or int(config["execution"]["max_query_batch_size"])
    batch_wait_ms = (args.batch_wait_ms if args.batch_wait_ms is not None
                     else float(config["execution"]["batch_collection_window_ms"]))
    manifest = args.manifest
    output = args.output
    image_artifacts = args.image_artifacts
    output.parent.mkdir(parents=True, exist_ok=True)
    config_hash = digest_json(config)
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))

    def process_row(row: dict, predictor) -> dict:
        image, clean_label = target[3](row, args.data_root)
        image_id = manifest_image_id(row)
        init_key = cache_key(args.dataset, args.target, image_id, args.seed)
        init_path = args.initialization_cache / f"{init_key}.npz"
        def no_start(reason: str) -> dict:
            # No usable adversarial start for this image: it stays in the
            # denominator as a failure of every attack (make_paper_outputs
            # applies the same outcome to every attack on this image).
            return {
                "dataset": args.dataset, "target": args.target, "attack": args.attack,
                "attack_revision": args.attack_revision, "seed": args.seed,
                "image_id": image_id, "clean_label": int(clean_label), "budget": args.budget,
                "success_by_rmse_threshold": {str(t): False for t in (0.01, 0.05, 0.1)},
                "reported_queries_to_outcome_by_threshold": {
                    str(t): args.budget for t in (0.01, 0.05, 0.1)},
                "query_curve": [], "final_rmse": None, "final_l2": None,
                "failure_reason": reason, "config_sha256": config_hash,
            }
        if not init_path.exists():
            return no_start("no_initial_adversarial")
        init_result, init_metadata = load_cache(init_path)
        cache_matches = (
            init_metadata.get("image_id") == image_id
            and init_metadata.get("target") == args.target
            and int(init_metadata.get("seed", -1)) == args.seed
            and init_metadata.get("config_sha256") == config_hash
            and digest_json(init_metadata.get("target_metadata", {})) == digest_json(target_metadata)
        )
        if not cache_matches:
            raise RuntimeError(f"initialization cache metadata mismatch for {image_id}")
        image = np.asarray(image, dtype=np.float32)
        initial_adv = np.asarray(init_result.adversarial, dtype=np.float32)
        # The cached start lies close to the boundary; under batched GPU inference
        # its label can flip back.  Check it once (not charged to the attack) so a
        # baseline that verifies its start cannot abort the whole job.
        if int(predictor(initial_adv)) == int(clean_label):
            return no_start("initial_not_adversarial")
        image_seed = int(hashlib.sha256(
            f"{args.seed}\0{args.target}\0{image_id}".encode()
        ).hexdigest()[:8], 16)
        oracle = CountingOracle(
            predictor, budget=args.budget, evaluations_per_call=evals_per_call,
            initialization_evaluations=int(init_result.base_evaluations),
        )
        attack = attack_builder(args.attack)
        try:
            result = attack(image, int(clean_label), initial_adv, oracle,
                            args.budget, image_seed, config)
        except QueryBudgetExceeded:
            result = {"failure_reason": "query_budget", "final_rmse": None}
        except ValueError as exc:            # a baseline found its start not adversarial
            if "not adversarial" not in str(exc):
                raise
            return no_start("initial_not_adversarial")
        counts = oracle.counts
        adversarial = result.get("adversarial")
        adversarial_artifact = None
        if adversarial is not None and image_artifacts is not None:
            artifact_key = cache_key(args.dataset, args.target, image_id, args.seed)
            artifact_path = (image_artifacts / args.dataset / args.target / args.attack
                             / f"seed{args.seed}" / f"budget{args.budget}"
                             / f"{artifact_key}.npz")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(artifact_path,
                                adversarial=np.asarray(adversarial, dtype=np.float32))
            adversarial_artifact = str(artifact_path.resolve())
        verified_label = None
        verification_evaluations = 0
        if adversarial is not None:
            verified_label = int(predictor(np.asarray(adversarial, dtype=np.float32)))
            verification_evaluations = evals_per_call
        measured_rmse = rmse(image, adversarial) if adversarial is not None else result.get("final_rmse")
        measured_l2 = l2_distance(image, adversarial) if adversarial is not None else result.get("final_l2")
        thresholds = (0.01, 0.05, 0.1)
        verified_success = {
            str(t): bool(verified_label is not None and verified_label != int(clean_label)
                         and measured_rmse is not None and measured_rmse <= t)
            for t in thresholds
        }
        return {
            "dataset": args.dataset, "target": args.target,
            "target_checkpoint_sha256": target_metadata.get("checkpoint_sha256"),
            "target_metadata": target_metadata, "attack": args.attack,
            "attack_revision": args.attack_revision, "attack_commit": args.attack_revision,
            "seed": args.seed,
            "image_id": image_id, "clean_label": int(clean_label),
            "initialization_base_evaluations": counts.initialization_evaluations,
            "attack_base_evaluations": counts.base_model_evaluations - counts.initialization_evaluations,
            "total_base_evaluations": counts.base_model_evaluations,
            "budget": args.budget,
            "verification_base_evaluations": verification_evaluations,
            "oracle_calls": counts.oracle_calls,
            "success_by_rmse_threshold": verified_success,
            "query_curve": result.get("query_curve", []),
            "adversarial_artifact": adversarial_artifact,
            "iterations": result.get("iterations"),
            "invalid_candidate_retries": result.get("invalid_candidate_retries"),
            "mean_clipped_pixel_fraction": result.get("mean_clipped_pixel_fraction"),
            "max_clipped_pixel_fraction": result.get("max_clipped_pixel_fraction"),
            "max_clip_delta": result.get("max_clip_delta"),
            "final_rmse": measured_rmse, "final_l2": measured_l2,
            "verified_final_label": verified_label,
            # Queries to success = first confirmed query reaching the threshold on the
            # attack's own curve; failures are charged at the budget (Section 4.1).
            "reported_queries_to_outcome_by_threshold": {
                str(t): ((queries_to_threshold(result.get("query_curve", []), t)
                          or counts.base_model_evaluations)
                         if verified_success[str(t)] else args.budget)
                for t in thresholds
            },
            "attack_settings": result.get("attack_settings"),
            "failure_reason": result.get("failure_reason") or (
                None if any(verified_success.values()) else "not_successful_within_budget"
            ),
            "config_sha256": config_hash,
        }

    batcher = (DynamicBatchPredictor(batch_predict, max_batch_size=max_batch_size,
                                    max_wait_ms=batch_wait_ms)
               if batch_predict is not None else None)
    context = batcher if batcher is not None else nullcontext(predict_one)
    # Resume: keep finished images already in the output (same config, attack,
    # seed and budget) and append each new record as soon as it is done.
    done: set[str] = set()
    if output.exists():
        kept = []
        for line in output.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue                      # partial last line from an interruption
            if (rec.get("config_sha256") == config_hash and rec.get("attack") == args.attack
                    and rec.get("seed") == args.seed and rec.get("budget") == args.budget):
                done.add(str(rec["image_id"]))
                kept.append(line)
        output.write_text("".join(l + "\n" for l in kept))
    pending = [row for row in rows if manifest_image_id(row) not in done]
    print(f"{args.attack} {args.target} seed {args.seed} budget {args.budget}: "
          f"{len(done)} done, {len(pending)} to run", flush=True)
    write_lock = Lock()
    n_written = 0
    with context as predictor, output.open("a") as sink:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_row, row, predictor) for row in pending]
            for future in as_completed(futures):
                record = future.result()
                with write_lock:
                    sink.write(json.dumps(record, sort_keys=True) + "\n")
                    sink.flush()
                    n_written += 1
                if n_written % 20 == 0:
                    print(f"  {n_written}/{len(pending)} images", flush=True)
    records = [json.loads(l) for l in output.read_text().splitlines() if l.strip()]
    metadata = {
        "dataset": args.dataset, "target": args.target, "attack": args.attack,
        "seed": args.seed, "budget": args.budget, "config_sha256": config_hash,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "device": args.device},
        "execution": {"image_workers": workers, "max_query_batch_size": max_batch_size,
                      "batch_collection_window_ms": batch_wait_ms},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": len(records), "output": str(output),
    }
    output.with_suffix(output.suffix + ".meta.json").write_text(json.dumps(metadata, indent=2))
    print(f"wrote {len(records)} per-image records to {output}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("experiment_config.json"))
    p.add_argument("--dataset", choices=["imagenet", "cifar10"], required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--attack", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--initialization-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--image-artifacts", type=Path,
                   help="optional local directory for compressed adversarial arrays used by qualitative figures")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model-factory", required=True)
    p.add_argument("--attack-factory", required=True)
    p.add_argument("--attack-revision", default="unrecorded")
    p.add_argument("--workers", type=int)
    p.add_argument("--max-batch-size", type=int)
    p.add_argument("--batch-wait-ms", type=float)
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
