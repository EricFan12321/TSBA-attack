"""Small-cohort ImageNet run for the 'Success versus queries' figure.

Runs every attack on N correctly classified ImageNet images (default 10) and
draws the figure with `plot_results.py`, the script the Python Script Guide
names for success_vs_queries.png. This is a pilot of the figure, not the paper
experiment (that uses the 200-image manifest and `experiment_runner.py`).

Steps
1. Select images: shuffle the local validation JPEGs with a fixed seed and keep
   the first N the target classifies correctly (same rule as the main protocol,
   applied to the local subset). Saved as a manifest CSV.
2. For each image: one seeded shared initial adversarial example; its queries
   count toward every attack's 1,000-query cap.
3. Run each attack, check the final label once (not counted), and append one
   JSON line per (image, attack) in the experiment_runner.py record format.
   Re-running skips (image, attack) pairs already recorded, so an interrupted
   run can be resumed.
4. Call plot_results.py on the combined JSONL: success_vs_queries.png,
   query_distortion.png and curve_summary.csv (failures stay in the
   denominator, success = confirmed adversarial with RMSE <= threshold).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from initialization import find_initial_adversarial
from metrics import l2_distance, rmse
from smoke_compare_attacks_cifar import (ATTACKS, DEFAULT_ATTACKS, LABELS, SHARED,
                                         _run_one, queries_to_threshold)
from smoke_compare_attacks_imagenet import (DEFAULT_DATA, DEFAULT_ROOT,
                                            _default_device, list_images, load_image)
from torchvision_target_factory import build_target

THRESHOLDS = (0.01, 0.05, 0.1)
PLOT_BUDGETS = [10, 25, 50, 100, 150, 250, 400, 600, 1000]


def select_images(data_root, files, class_index, predictor, seed, n, max_checks):
    order = np.random.default_rng(seed).permutation(len(files))
    chosen, checked = [], 0
    for position in order[:max_checks]:
        relative_path, wnid = files[int(position)]
        label = class_index[wnid]
        checked += 1
        if int(predictor(load_image(data_root, relative_path))) == label:
            chosen.append({"rank": len(chosen) + 1, "filename": relative_path,
                           "wnid": wnid, "label_idx": label})
            if len(chosen) == n:
                return chosen, checked
    raise RuntimeError(f"only {len(chosen)} of {checked} shuffled images were correct; "
                       f"need {n}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--target", default="resnet50")
    parser.add_argument("--num-images", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SHARED["seed"])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=DEFAULT_ATTACKS)
    parser.add_argument("--dct-ratio", type=float, default=0.125)
    parser.add_argument("--rmse-threshold", type=float, default=0.05)
    parser.add_argument("--device", default=_default_device())
    parser.add_argument("--out-dir", type=Path,
                        default=DEFAULT_ROOT / "results" / "imagenet_success_vs_queries_pilot")
    parser.add_argument("--max-selection-checks", type=int, default=200)
    args = parser.parse_args()

    out_dir = args.out_dir / args.target / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    manifest_path = out_dir / f"manifest_{args.num_images}img.csv"

    predictor, metadata, *_ = build_target(args.target, args.device)
    files, class_index = list_images(args.data_root)

    if manifest_path.exists():
        with manifest_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        print(f"reusing {manifest_path.name} ({len(rows)} images)")
    else:
        rows, checked = select_images(args.data_root, files, class_index, predictor,
                                      args.seed, args.num_images, args.max_selection_checks)
        with manifest_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"selected {len(rows)} images (checked {checked}) -> {manifest_path.name}")

    done = set()
    if records_path.exists():
        for line in records_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["image_id"], r["attack_key"]))

    started_all = time.perf_counter()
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
        for name in args.attacks:
            if (image_id, name) in done:
                continue
            t0 = time.perf_counter()
            record = {
                "dataset": "imagenet", "target": args.target, "seed": args.seed,
                "attack": LABELS[name], "attack_key": name, "image_id": image_id,
                "clean_label": clean_label, "budget": SHARED["query_cap"],
                "initialization_base_evaluations": init_calls,
                "initialization_rmse": rmse(clean, initial_adv),
                "target_metadata": metadata, "cohort": "pilot_local_subset",
            }
            try:
                result, settings = _run_one(name, clean, initial_adv, clean_label, predictor,
                                            init_calls, image_seed, args.dct_ratio)
                adversarial = np.asarray(result["adversarial"], dtype=np.float32)
                final_label = int(predictor(adversarial))  # verification, not counted
                final_rmse = rmse(clean, adversarial)
                confirmed = final_label != clean_label
                first_hit = queries_to_threshold(result["query_curve"], THRESHOLDS)
                record.update({
                    "settings": settings,
                    "total_base_evaluations": result["total_base_evaluations"],
                    "attack_base_evaluations": result["attack_base_evaluations"],
                    "verification_base_evaluations": 1,
                    "verified_final_label": final_label,
                    "final_rmse": final_rmse, "final_l2": l2_distance(clean, adversarial),
                    "success_by_rmse_threshold": {
                        str(t): bool(confirmed and final_rmse <= t) for t in THRESHOLDS},
                    # first query at which the confirmed RMSE reached each threshold;
                    # failures charged at the cap
                    "queries_to_rmse_threshold": first_hit,
                    "reported_queries_to_outcome_by_threshold": {
                        k: (v if v is not None else SHARED["query_cap"])
                        for k, v in first_hit.items()},
                    "query_curve": result["query_curve"],
                    "stop_reason": result.get("stop_reason"),
                    "failure_reason": None if confirmed else "final_label_not_adversarial",
                })
            except Exception as exc:  # keep the image in the cohort as a failure
                record.update({"failure_reason": f"{type(exc).__name__}: {exc}",
                               "query_curve": [], "final_rmse": None,
                               "success_by_rmse_threshold": {str(t): False for t in THRESHOLDS}})
            record["wall_seconds"] = round(time.perf_counter() - t0, 2)
            with records_path.open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            hit = record.get("queries_to_rmse_threshold", {}).get(str(args.rmse_threshold))
            final_text = (f"{record['final_rmse']:.4f}" if record.get("final_rmse") is not None
                          else "error")
            print(f"  [{row['rank']}/{len(rows)}] {LABELS[name]:<16} RMSE {final_text}  "
                  f"q@{args.rmse_threshold}: {hit if hit is not None else '-'}  "
                  f"({record['wall_seconds']} s)", flush=True)
    print(f"attacks finished in {time.perf_counter() - started_all:.0f} s; records: {records_path}")

    command = [sys.executable, str(Path(__file__).with_name("plot_results.py")),
               str(records_path), "--out-dir", str(out_dir), "--target", args.target,
               "--dataset", "imagenet", "--seed", str(args.seed),
               "--rmse-threshold", str(args.rmse_threshold),
               "--budgets", *[str(b) for b in PLOT_BUDGETS]]
    subprocess.run(command, check=True)
    print(f"figure: {out_dir / 'success_vs_queries.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
