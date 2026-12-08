"""Small-cohort ImageNet run of the TSBA ablation (Table 3).

Pilot of 'Experiment 3 Table 3 Ablation study': each TSBA variant runs on the
same N correctly classified images (default 10), from the same shared starting
point per image, with the same 1,000-query cap and RMSE threshold. Only the
ablated component changes between rows.

Rows (all built on TSBA as in the revised manuscript):
  TSBA full                 28x28 DCT subspace (ratio 0.125, calibrated), orthogonal steps,
                            binary-search boundary projection
  w/o Projection            no binary search; each step is pulled toward the
                            clean image by an adaptive fraction (start 5%) and
                            checked with one query (see TSBAParams.projection)
  w/o Tangent               same subspace, directions not orthogonalized
                            against the source direction
  w/o Subspace              full-image Gaussian directions (still orthogonal)
  56x56 DCT block           ratio 0.25 (56x56 on 224x224)

Image selection reuses the success-vs-queries pilot manifest when present, so
both pilots use the same images. Outputs (results/imagenet_ablation_pilot/...):
records.jsonl (resumable), table.csv, table.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from statistics import median

import numpy as np

from initialization import find_initial_adversarial
from metrics import l2_distance, rmse
from run_success_vs_queries_imagenet import select_images
from smoke_compare_attacks_cifar import SHARED, queries_to_threshold
from smoke_compare_attacks_imagenet import (DEFAULT_DATA, DEFAULT_ROOT, _default_device,
                                            list_images, load_image)
from query_oracle import CountingOracle
from subspace import DCTSubspace, FullSpaceGaussian
from torchvision_target_factory import build_target
from tsba import TSBAParams, run_tsba

THRESHOLDS = (0.01, 0.05, 0.1)
VARIANTS = ["full", "no_projection", "no_tangent", "no_subspace", "dct_56"]
LABELS = {"full": "TSBA full", "no_projection": "w/o Projection",
          "no_tangent": "w/o Tangent", "no_subspace": "w/o Subspace (full-space Gaussian)",
          "dct_56": "56x56 DCT block"}


def variant_setup(variant: str, shape):
    channels, height, width = shape
    params = TSBAParams()
    ratio = 0.125  # calibrated ImageNet block (28x28)
    if variant == "no_projection":
        params = TSBAParams(projection="none")
    if variant == "no_subspace":
        return params, FullSpaceGaussian(height, width, channels)
    if variant == "dct_56":
        ratio = 0.25
    subspace = DCTSubspace.from_ratio(height, width, channels, ratio=ratio,
                                      orthogonal=(variant != "no_tangent"))
    return params, subspace


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def build_table(records: list[dict], threshold: float, cap: int) -> list[dict]:
    rows = []
    key = str(threshold)
    for variant in VARIANTS:
        recs = [r for r in records if r["variant"] == variant]
        if not recs:
            continue
        n = len(recs)
        successes = sum(bool(r["success_by_rmse_threshold"].get(key)) for r in recs)
        low, high = wilson(successes, n)
        rmses = [r["final_rmse"] for r in recs if r.get("final_rmse") is not None]
        l2s = [r["final_l2"] for r in recs if r.get("final_l2") is not None]
        queries = [r["reported_queries_to_outcome_by_threshold"].get(key, cap) for r in recs]
        stops = sorted({str(r.get("stop_reason")) for r in recs})
        rows.append({
            "variant": LABELS[variant], "n": n, "successes": successes,
            "success_rate": successes / n, "ci95_low": low, "ci95_high": high,
            "failures": n - successes,
            "median_rmse": median(rmses) if rmses else None, "n_rmse": len(rmses),
            "median_l2": median(l2s) if l2s else None,
            "mean_queries_to_success_or_cap": sum(queries) / n,
            "stop_reasons": ";".join(stops),
        })
    return rows


def write_table(rows: list[dict], out_dir: Path, threshold: float, n_images: int):
    with (out_dir / "table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Table 3 pilot: TSBA ablation, ImageNet, "
             f"{n_images} images, budget {SHARED['query_cap']:,}, RMSE <= {threshold:g}", "",
             f"| Variant | Success at RMSE <= {threshold:g} | 95% CI | Median RMSE | "
             f"Median L2 | Mean queries to success or cap |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['successes']}/{r['n']} ({100 * r['success_rate']:.0f}%) | "
            f"{100 * r['ci95_low']:.0f}-{100 * r['ci95_high']:.0f}% | "
            f"{r['median_rmse']:.4f} | {r['median_l2']:.2f} | "
            f"{r['mean_queries_to_success_or_cap']:.0f} |")
    text = "\n".join(lines) + "\n"
    (out_dir / "table.md").write_text(text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--target", default="resnet50")
    parser.add_argument("--num-images", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SHARED["seed"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--rmse-threshold", type=float, default=0.05)
    parser.add_argument("--device", default=_default_device())
    parser.add_argument("--out-dir", type=Path,
                        default=DEFAULT_ROOT / "results" / "imagenet_ablation_pilot")
    parser.add_argument("--max-selection-checks", type=int, default=200)
    args = parser.parse_args()

    out_dir = args.out_dir / args.target / f"seed{args.seed}" / "tsba_e"
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    shared_manifest = (DEFAULT_ROOT / "results" / "imagenet_success_vs_queries_pilot"
                       / args.target / f"seed{args.seed}" / f"manifest_{args.num_images}img.csv")
    manifest_path = out_dir / f"manifest_{args.num_images}img.csv"

    predictor, metadata, *_ = build_target(args.target, args.device)
    files, class_index = list_images(args.data_root)
    source = manifest_path if manifest_path.exists() else (
        shared_manifest if shared_manifest.exists() else None)
    if source is not None:
        with source.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        print(f"reusing {source} ({len(rows)} images)")
    else:
        rows, checked = select_images(args.data_root, files, class_index, predictor,
                                      args.seed, args.num_images, args.max_selection_checks)
        print(f"selected {len(rows)} images (checked {checked})")
    with manifest_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    done = set()
    if records_path.exists():
        for line in records_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["image_id"], r["variant"]))

    cap = SHARED["query_cap"]
    started = time.perf_counter()
    for row in rows:
        image_id = row["filename"]
        clean = load_image(args.data_root, image_id)
        clean_label = int(predictor(clean))
        if clean_label != int(row["label_idx"]):
            raise RuntimeError(f"{image_id} is no longer classified correctly")
        image_seed = (args.seed * 1_000_003 + int(row["rank"])) % (2**31)
        init_calls = 0

        def counted(image):
            nonlocal init_calls
            init_calls += 1
            return predictor(image)

        init = find_initial_adversarial(clean, clean_label, counted, seed=image_seed,
                                        initial_sigma=SHARED["initial_sigma"],
                                        max_attempts=SHARED["max_initialization_attempts"])
        initial_adv = np.asarray(init.adversarial, dtype=np.float32)
        for variant in args.variants:
            if (image_id, variant) in done:
                continue
            t0 = time.perf_counter()
            params, subspace = variant_setup(variant, clean.shape)
            oracle = CountingOracle(predictor, budget=cap, evaluations_per_call=1,
                                    initialization_evaluations=init_calls)
            result = run_tsba(clean, initial_adv, clean_label, oracle, subspace, params,
                              image_seed)
            adversarial = np.asarray(result["adversarial"], dtype=np.float32)
            final_label = int(predictor(adversarial))  # verification, not counted
            confirmed = final_label != clean_label
            final_rmse = rmse(clean, adversarial)
            first_hit = queries_to_threshold(result["query_curve"], THRESHOLDS)
            record = {
                "dataset": "imagenet", "target": args.target, "seed": args.seed,
                "budget": cap, "base": "tsba_e", "variant": variant,
                "attack": f"tsba_{variant}", "image_id": image_id,
                "clean_label": clean_label, "verified_final_label": final_label,
                "initialization_base_evaluations": init_calls,
                "total_base_evaluations": oracle.counts.base_model_evaluations,
                "final_rmse": final_rmse, "final_l2": l2_distance(clean, adversarial),
                "success_by_rmse_threshold": {
                    str(t): bool(confirmed and final_rmse <= t) for t in THRESHOLDS},
                "queries_to_rmse_threshold": first_hit,
                "reported_queries_to_outcome_by_threshold": {
                    k: (v if v is not None else cap) for k, v in first_hit.items()},
                "query_curve": result["query_curve"], "stop_reason": result.get("stop_reason"),
                "iterations": result.get("iterations"),
                "subspace_dimension": subspace.dimension,
                "params": {k: v for k, v in params.__dict__.items()},
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
            with records_path.open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            hit = first_hit.get(str(args.rmse_threshold))
            print(f"  [{row['rank']}/{len(rows)}] {LABELS[variant]:<36} RMSE {final_rmse:.4f}  "
                  f"q@{args.rmse_threshold}: {hit if hit is not None else '-'}  "
                  f"({record['wall_seconds']} s)", flush=True)
    print(f"variants finished in {time.perf_counter() - started:.0f} s")

    records = [json.loads(l) for l in records_path.read_text().splitlines() if l.strip()]
    records = [r for r in records if r["image_id"] in {row["filename"] for row in rows}]
    table = build_table(records, args.rmse_threshold, cap)
    print()
    print(write_table(table, out_dir, args.rmse_threshold, len(rows)))
    print(f"table: {out_dir / 'table.md'} and table.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
