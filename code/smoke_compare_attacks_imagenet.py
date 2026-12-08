"""One-image ImageNet smoke comparison: TSBA and the baseline attacks.

Harness check only (not a paper experiment). It mirrors
`smoke_compare_attacks_cifar.py` at ImageNet resolution (3x224x224):

1. Select the image: shuffle the local validation JPEGs with a fixed seed and
   keep the first one the target classifies correctly. The choice is written to
   a one-row manifest; pass `--manifest` to reuse it on later runs.
2. Build one seeded Gaussian initial adversarial example shared by all attacks;
   its queries count toward every attack's 1,000-query cap.
3. Run each attack with its own counting oracle, re-check the final label once
   (not counted), and save comparison_result.json, comparison_images.npz and
   rmse_vs_queries.png.

Data layout expected by --data-root: one folder per class named by WordNet ID
(e.g. n01440764/ILSVRC2012_val_00048204.JPEG). Class indices follow the sorted
WordNet IDs, which is the label order of the torchvision ImageNet weights.
Preprocessing matches `torchvision_target_factory.py`: resize 256 (bilinear,
antialias), center crop 224, values in [0, 1]; normalization is inside the model.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from initialization import find_initial_adversarial
from metrics import l2_distance, rmse
from smoke_compare_attacks_cifar import (DEFAULT_ATTACKS, ATTACKS, LABELS, SHARED,
                                         _plot, _run_one, queries_to_threshold)
from torchvision_target_factory import build_target

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = DEFAULT_ROOT / "dataset" / "imagenet" / "imagenet"
DEFAULT_OUT = DEFAULT_ROOT / "results" / "imagenet_attack_comparison_smoke"
PREPROCESS = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def list_images(data_root: Path) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Return (relative path, wnid) pairs and the sorted-wnid -> index map."""
    wnids = sorted(p.name for p in data_root.iterdir() if p.is_dir() and p.name.startswith("n"))
    if len(wnids) != 1000:
        raise ValueError(f"expected 1000 WordNet-ID class folders under {data_root}, "
                         f"found {len(wnids)}")
    files = []
    for wnid in wnids:
        for path in sorted((data_root / wnid).iterdir()):
            if path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                files.append((f"{wnid}/{path.name}", wnid))
    if not files:
        raise ValueError(f"no images found under {data_root}")
    return files, {wnid: i for i, wnid in enumerate(wnids)}


def load_image(data_root: Path, relative_path: str) -> np.ndarray:
    with Image.open(data_root / relative_path) as image:
        return PREPROCESS(image.convert("RGB")).numpy().astype(np.float32)


def select_image(data_root, files, class_index, predictor, seed, max_checks):
    order = np.random.default_rng(seed).permutation(len(files))
    checked = []
    for position in order[:max_checks]:
        relative_path, wnid = files[int(position)]
        label = class_index[wnid]
        image = load_image(data_root, relative_path)
        prediction = int(predictor(image))
        checked.append({"filename": relative_path, "label_idx": label, "pred_idx": prediction})
        if prediction == label:
            return {"rank": 1, "filename": relative_path, "wnid": wnid,
                    "label_idx": label, "pred_idx": prediction}, checked
    raise RuntimeError(
        f"none of the first {len(checked)} shuffled images was classified correctly; "
        "check the class-folder order and preprocessing")


def write_manifest(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def read_manifest(path: Path) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"smoke test expects exactly one manifest row, found {len(rows)}")
    return rows[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--target", default="resnet50",
                        choices=["vgg19", "resnet50", "inception_v3", "vit_b_32",
                                 "densenet161", "efficientnet_b0"])
    parser.add_argument("--manifest", type=Path, default=None,
                        help="reuse a one-row manifest instead of selecting a new image")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default=_default_device())
    parser.add_argument("--seed", type=int, default=SHARED["seed"])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=DEFAULT_ATTACKS)
    parser.add_argument("--dct-ratio", type=float, default=0.125,
                        help="TSBA: share of DCT frequencies kept per side "
                             "(0.125 -> 28x28 on 224x224 ImageNet, calibrated)")
    parser.add_argument("--max-selection-checks", type=int, default=50)
    args = parser.parse_args()

    out_dir = args.out_dir / args.target
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "comparison_result.json"
    record = {
        "status": "started", "dataset": "ImageNet-val-local-subset", "target": args.target,
        "data_root": str(args.data_root.resolve()), "seed": args.seed,
        "shared_settings": {**SHARED, "seed": args.seed},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "device": args.device,
        "note": "Harness check on one image; not evidence for paper claims.",
        "attacks": {},
    }
    try:
        predictor, metadata, *_ = build_target(args.target, args.device)
        record["model_metadata"] = metadata
        files, class_index = list_images(args.data_root)
        record["local_images"] = len(files)

        if args.manifest is not None:
            manifest_path = args.manifest
            row = read_manifest(manifest_path)
            record["selection"] = {"source": "existing manifest"}
        else:
            row, checked = select_image(args.data_root, files, class_index, predictor,
                                        args.seed, args.max_selection_checks)
            manifest_path = (DEFAULT_ROOT / "results" / "manifests" / "imagenet"
                             / f"seed{args.seed}" / f"{args.target}_smoke.csv")
            write_manifest(manifest_path, row)
            record["selection"] = {"source": "seeded shuffle of local images",
                                   "images_checked": len(checked),
                                   "correct_among_checked": sum(
                                       c["label_idx"] == c["pred_idx"] for c in checked)}
        record["manifest"] = str(manifest_path.resolve())

        clean = load_image(args.data_root, row["filename"])
        true_label = class_index[row["filename"].split("/")[0]]
        clean_label = int(predictor(clean))
        record.update({"filename": row["filename"], "true_label": true_label,
                       "clean_label": clean_label, "image_shape": list(clean.shape)})
        if clean_label != true_label or clean_label != int(row["label_idx"]):
            raise ValueError("manifest image is not correctly classified by the loaded target")

        init_calls = 0

        def counted_predict(image):
            nonlocal init_calls
            init_calls += 1
            return predictor(image)

        init = find_initial_adversarial(clean, clean_label, counted_predict, seed=args.seed,
                                        initial_sigma=SHARED["initial_sigma"],
                                        max_attempts=SHARED["max_initialization_attempts"])
        initial_adv = np.asarray(init.adversarial, dtype=np.float32)
        record["initialization"] = {"base_evaluations": init_calls, "attempts": init.attempts,
                                    "sigma_used": init.sigma_used,
                                    "rmse": rmse(clean, initial_adv)}
        images = {"clean": clean, "initial_adversarial": initial_adv}

        for name in args.attacks:
            started = time.perf_counter()
            try:
                result, settings = _run_one(name, clean, initial_adv, clean_label, predictor,
                                            init_calls, args.seed, args.dct_ratio)
                final_adv = np.asarray(result["adversarial"], dtype=np.float32)
                if final_adv.shape != clean.shape or not np.isfinite(final_adv).all():
                    raise ValueError("invalid adversarial array")
                if float(final_adv.min()) < 0.0 or float(final_adv.max()) > 1.0:
                    raise ValueError("adversarial output is outside [0,1]")
                final_label = int(predictor(final_adv))  # independent check, not counted
                entry = {k: v for k, v in result.items() if k != "adversarial"}
                entry.update({
                    "settings": settings, "final_label": final_label,
                    "label_changed": final_label != clean_label,
                    "success": final_label != clean_label,
                    "final_rmse": rmse(clean, final_adv),
                    "final_l2": l2_distance(clean, final_adv),
                    "verification_base_evaluations": 1,
                    "queries_to_rmse_threshold": queries_to_threshold(result["query_curve"]),
                    "status": "success" if final_label != clean_label else "attack_failed",
                })
                images[name] = final_adv.astype(np.float16)
            except Exception as exc:
                entry = {"status": "error", "failure_reason": f"{type(exc).__name__}: {exc}",
                         "traceback": traceback.format_exc()}
            entry["wall_seconds"] = round(time.perf_counter() - started, 2)
            record["attacks"][name] = entry
            print(f"  {LABELS[name]} done in {entry['wall_seconds']} s", flush=True)

        np.savez_compressed(out_dir / "comparison_images.npz", **images)
        _plot({k: v for k, v in record["attacks"].items() if v.get("status") == "success"},
              out_dir / "rmse_vs_queries.png",
              title=f"ImageNet {args.target} smoke test (1 image)")
        ok = all(v.get("status") == "success" for v in record["attacks"].values())
        record["status"] = "success" if ok else "partial"
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")

        print(f"image {row['filename']} (label {clean_label}); shared init used "
              f"{init_calls} queries, RMSE {record['initialization']['rmse']:.4f}")
        thresholds = list(next(iter(record["attacks"].values()), {})
                          .get("queries_to_rmse_threshold", {}).keys())
        header = "  ".join(f"q@{t:<5}" for t in thresholds)
        print(f"{'attack':<17}{'label':<10}{'final RMSE':>11}{'L2':>9}{'queries':>9}  "
              f"{header}  stop")
        for name, e in record["attacks"].items():
            if e["status"] == "error":
                print(f"{LABELS[name]:<17}error: {e['failure_reason']}")
                continue
            q = "  ".join(f"{str(v if v is not None else '-'):<7}"
                          for v in e["queries_to_rmse_threshold"].values())
            change = f"{clean_label}->{e['final_label']}"
            print(f"{LABELS[name]:<17}{change:<10}"
                  f"{e['final_rmse']:>11.4f}{e['final_l2']:>9.3f}"
                  f"{e['total_base_evaluations']:>9}  {q}  {e.get('stop_reason', '-')}")
        print("q@t = queries to first reach RMSE <= t (option 1); "
              "final RMSE at the budget (option 2)")
        print(f"saved {record_path}")
        return 0 if ok else 1
    except Exception as exc:
        record.update({"status": "error", "failure_reason": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()})
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
        print(f"ImageNet smoke test error; details saved to {record_path}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
