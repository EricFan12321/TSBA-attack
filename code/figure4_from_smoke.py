"""Build Figure 4 (qualitative comparison) from a smoke-test comparison run.

`generate_qualitative_figure.py` normally reads `experiment_runner.py` JSONL
written with --image-artifacts. A smoke run (`smoke_compare_attacks_imagenet.py`
or `smoke_compare_attacks_cifar.py`) already stores the clean image and every
attack's adversarial image, so this script converts it into that input format
and then calls `generate_qualitative_figure.py` unchanged in behaviour:

  results/<smoke dir>/<target>/comparison_result.json + comparison_images.npz
    -> <out-dir>/records.jsonl, manifest.csv, artifacts/<attack>.npz, clean.npz
    -> <out-dir>/figure4_qualitative.png (+ .meta.json)

No model is loaded: the clean image comes from the saved arrays, through
`npz_clean_factory`, which satisfies the figure script's --model-factory slot.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Smoke-test attack keys -> keys used by generate_qualitative_figure.py
KEY_MAP = {"triangle": "triangle_attack"}
THRESHOLDS = ("0.01", "0.05", "0.1")


def npz_clean_factory(target_name: str, device: str):
    """--model-factory stand-in: load the clean image saved by the smoke run."""
    def load_example(row: dict, data_root: Path):
        with np.load(Path(data_root) / "clean.npz") as item:
            return np.asarray(item["clean"], dtype=np.float32), int(row["label_idx"])
    return None, {"target": target_name, "source": "smoke-run arrays"}, 1, load_example


def convert(smoke_dir: Path, out_dir: Path) -> tuple[dict, list[str]]:
    record = json.loads((smoke_dir / "comparison_result.json").read_text())
    images = np.load(smoke_dir / "comparison_images.npz")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "artifacts").mkdir(exist_ok=True)
    clean = np.asarray(images["clean"], dtype=np.float32)
    np.savez_compressed(out_dir / "clean.npz", clean=clean)
    image_id = str(record.get("filename") or record.get("dataset_index"))
    label = int(record["clean_label"])
    with (out_dir / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rank", "filename", "label_idx"])
        writer.writeheader()
        writer.writerow({"rank": 1, "filename": image_id, "label_idx": label})

    dataset = "cifar10" if "CIFAR" in str(record.get("dataset", "")).upper() else "imagenet"
    budget = int(record["shared_settings"]["query_cap"])
    rows, attacks = [], []
    for name, entry in record["attacks"].items():
        if entry.get("status") == "error" or name not in images.files:
            continue
        key = KEY_MAP.get(name, name)
        artifact = out_dir / "artifacts" / f"{key}.npz"
        adversarial = np.asarray(images[name], dtype=np.float32)
        np.savez_compressed(artifact, adversarial=adversarial)
        confirmed = bool(entry.get("label_changed"))
        final_rmse = float(entry["final_rmse"])
        first_hit = entry.get("queries_to_rmse_threshold", {})
        rows.append({
            "dataset": dataset, "target": record["target"], "seed": int(record["seed"]),
            "budget": budget, "attack": key, "image_id": image_id, "clean_label": label,
            "final_rmse": final_rmse, "final_l2": float(entry["final_l2"]),
            "verified_final_label": entry.get("final_label"),
            # success = confirmed adversarial within the RMSE threshold
            "success_by_rmse_threshold": {
                t: bool(confirmed and final_rmse <= float(t)) for t in THRESHOLDS},
            # first query at which the threshold was reached (cap if never)
            "reported_queries_to_outcome_by_threshold": {
                t: (first_hit.get(t) if first_hit.get(t) is not None else budget)
                for t in THRESHOLDS},
            "total_base_evaluations": entry.get("total_base_evaluations"),
            "adversarial_artifact": str(artifact.resolve()),
            "source": str((smoke_dir / "comparison_result.json").resolve()),
        })
        attacks.append(key)
    with (out_dir / "records.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    meta = {"dataset": dataset, "target": record["target"], "seed": int(record["seed"]),
            "budget": budget, "image_id": image_id}
    return meta, attacks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-dir", type=Path,
                        default=ROOT / "results" / "imagenet_attack_comparison_smoke" / "resnet50")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--rmse-threshold", type=float, default=0.05)
    parser.add_argument("--crop-size", type=int, default=56)
    args = parser.parse_args()
    out_dir = args.out_dir or (ROOT / "results" / "figure4_qualitative_smoke" / args.smoke_dir.name)

    meta, attacks = convert(args.smoke_dir, out_dir)
    print(f"converted {len(attacks)} attacks for {meta['image_id']}: {', '.join(attacks)}")
    output = out_dir / "figure4_qualitative.png"
    command = [
        sys.executable, str(Path(__file__).with_name("generate_qualitative_figure.py")),
        "--results", str(out_dir / "records.jsonl"), "--manifest", str(out_dir / "manifest.csv"),
        "--dataset", meta["dataset"], "--target", meta["target"],
        "--data-root", str(out_dir), "--model-factory", "figure4_from_smoke:npz_clean_factory",
        "--output", str(output), "--seed", str(meta["seed"]), "--budget", str(meta["budget"]),
        "--examples", "1", "--rmse-threshold", str(args.rmse_threshold),
        "--crop-size", str(args.crop_size),
    ]
    subprocess.run(command, check=True, cwd=Path(__file__).parent)
    print(f"figure: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
