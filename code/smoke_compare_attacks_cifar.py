"""One-image CIFAR-10 smoke comparison: TSBA vs Boundary Attack vs HSJA.

Harness check only (not a paper experiment). All attacks share the same clean
image, seeded Gaussian initialization, query cap, and counting oracle; the
initialization's evaluations count toward every attack's cap.

Attacks:
  * tsba_e - TSBA as in the revised manuscript (20 direction-estimation queries
             per iteration, step 0.6, DCT block = ratio of side);
  * boundary_attack, hsja - baselines;
  * qeba (QEBA-F, DCT subspace), geoda, surfree, triangle - subspace/geometric
    baselines ported from the authors' official code with their default
    settings (see baselines.py); qeba_s (QEBA-S, spatial subspace) is optional.

Two scores are reported per attack:
  * option 1 - queries needed to first reach each RMSE threshold (lower is better);
  * option 2 - final RMSE after the full query budget (lower is better).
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
from torchvision.datasets import CIFAR10

from baselines import (BoundaryAttackParams, GeoDAParams, HSJAParams, QEBAParams,
                       SurFreeParams, TriangleParams, run_boundary_attack, run_geoda,
                       run_hsja, run_qeba, run_surfree, run_triangle)
from cifar10_resnet20_factory import _predictor, build_model
from initialization import find_initial_adversarial
from metrics import l2_distance, rmse
from query_oracle import CountingOracle
from subspace import DCTSubspace
from tsba import TSBAParams, run_tsba

SHARED = {"initial_sigma": 1.0, "max_initialization_attempts": 12,
          "query_cap": 1000, "seed": 0}
ATTACKS = ("tsba_e", "boundary_attack", "hsja", "qeba", "geoda", "surfree",
           "triangle", "qeba_s")
DEFAULT_ATTACKS = ["tsba_e", "boundary_attack", "hsja", "qeba", "geoda",
                   "surfree", "triangle"]
LABELS = {"tsba_e": "TSBA",
          "boundary_attack": "Boundary Attack", "hsja": "HSJA", "qeba": "QEBA-F",
          "qeba_s": "QEBA-S", "geoda": "GeoDA", "surfree": "SurFree",
          "triangle": "Triangle Attack"}
BASELINES = {
    "boundary_attack": (run_boundary_attack, BoundaryAttackParams()),
    "hsja": (run_hsja, HSJAParams()),
    "qeba": (run_qeba, QEBAParams(subspace="dct")),
    "qeba_s": (run_qeba, QEBAParams(subspace="resize")),
    "geoda": (run_geoda, GeoDAParams()),
    "surfree": (run_surfree, SurFreeParams()),
    "triangle": (run_triangle, TriangleParams()),
}
RMSE_THRESHOLDS = (0.05, 0.02, 0.01)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "cifar10_attack_comparison_smoke"


def queries_to_threshold(curve, thresholds=RMSE_THRESHOLDS) -> dict:
    """Option 1: first query count at which the confirmed RMSE <= threshold."""
    reached = {}
    for t in thresholds:
        hit = next((p["base_model_evaluations"] for p in curve if p["rmse"] <= t), None)
        reached[str(t)] = hit
    return reached


def _load_row(path: Path) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"smoke test expects exactly one manifest row, found {len(rows)}")
    return rows[0]


def _run_one(name, clean, initial_adv, clean_label, predictor, init_calls, seed, dct_ratio):
    oracle = CountingOracle(predictor, budget=SHARED["query_cap"], evaluations_per_call=1,
                            initialization_evaluations=init_calls)
    if name == "tsba_e":
        params = TSBAParams()
        height, width = clean.shape[-2:]
        subspace = DCTSubspace.from_ratio(height, width, channels=3, ratio=dct_ratio)
        result = run_tsba(clean, initial_adv, clean_label, oracle, subspace, params, seed)
        settings = {**params.__dict__, "dct_ratio": dct_ratio,
                    "dct_low_frequency_shape": [subspace.low_h, subspace.low_w]}
    else:
        attack, params = BASELINES[name]
        result = attack(clean, initial_adv, clean_label, oracle, params, seed)
        settings = dict(params.__dict__)
    counts = oracle.counts
    if counts.base_model_evaluations > SHARED["query_cap"]:
        raise RuntimeError(f"{name}: query accounting exceeded the cap")
    if int(result["total_base_evaluations"]) != counts.base_model_evaluations:
        raise RuntimeError(f"{name}: result query count differs from the shared oracle")
    return result, dict(settings)


def _plot(records: dict, path: Path, title: str = "CIFAR-10 ResNet20 smoke test (1 image)") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"tsba_e": "#d62728",
              "boundary_attack": "#ff7f0e", "hsja": "#2ca02c", "qeba": "#9467bd",
              "qeba_s": "#c5b0d5", "geoda": "#8c564b", "surfree": "#e377c2",
              "triangle": "#17becf"}
    # TSBA solid and thicker; baselines thinner, some dashed, so the
    # lines stay distinguishable without relying on colour alone.
    styles = {"boundary_attack": ":", "hsja": "--",
              "qeba": "-.", "qeba_s": "-.", "geoda": "--", "surfree": "-.",
              "triangle": ":"}
    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    for name, rec in records.items():
        curve = rec.get("query_curve") or []
        if not curve:
            continue
        xs, ys, best = [], [], np.inf
        for point in curve:  # running best confirmed distortion, as a step curve
            best = min(best, point["rmse"])
            xs.append(point["base_model_evaluations"]); ys.append(best)
        xs.append(rec["total_base_evaluations"]); ys.append(best)
        ax.step(xs, ys, where="post", color=colors[name], label=LABELS[name],
                linestyle=styles.get(name, "-"),
                linewidth=2.2 if name.startswith("tsba") else 1.5)
    ax.set_xlabel("Model queries (incl. shared initialization)")
    ax.set_ylabel("RMSE to clean image")
    ax.set_yscale("log")
    for t in RMSE_THRESHOLDS:
        ax.axhline(t, color="0.6", linewidth=0.8, linestyle=":")
    ax.set_xlim(0, SHARED["query_cap"])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False,
              fontsize=8.5)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=SHARED["seed"])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=DEFAULT_ATTACKS)
    parser.add_argument("--dct-ratio", type=float, default=0.25,
                        help="TSBA: share of DCT frequencies kept per side "
                             "(0.25 -> 8x8 on CIFAR, same as 56x56 on ImageNet)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    record_path = args.out_dir / "comparison_result.json"
    record = {
        "status": "started", "dataset": "CIFAR-10-test", "target": "cifar10_resnet20_smoke",
        "manifest": str(args.manifest.resolve()), "seed": args.seed,
        "shared_settings": {**SHARED, "seed": args.seed},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "device": args.device,
        "note": "Harness check on one image; not evidence for paper claims.",
        "attacks": {},
    }
    try:
        row = _load_row(args.manifest)
        dataset = CIFAR10(args.data_root, train=False, download=False)
        pil_image, true_label = dataset[int(row["dataset_index"])]
        clean = np.asarray(pil_image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        model, metadata = build_model(args.device)
        predictor = _predictor(model, args.device)
        clean_label = int(predictor(clean))
        record.update({"dataset_index": int(row["dataset_index"]), "true_label": int(true_label),
                       "clean_label": clean_label, "model_metadata": metadata})
        if clean_label != int(true_label) or clean_label != int(row["label_idx"]):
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
            entry = {}
            started = time.perf_counter()
            try:
                result, settings = _run_one(name, clean, initial_adv, clean_label, predictor,
                                            init_calls, args.seed, args.dct_ratio)
                final_adv = np.asarray(result["adversarial"], dtype=np.float32)
                if final_adv.shape != (3, 32, 32) or not np.isfinite(final_adv).all():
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
                images[name] = final_adv
            except Exception as exc:
                entry = {"status": "error", "failure_reason": f"{type(exc).__name__}: {exc}",
                         "traceback": traceback.format_exc()}
            entry["wall_seconds"] = round(time.perf_counter() - started, 2)
            record["attacks"][name] = entry

        np.savez_compressed(args.out_dir / "comparison_images.npz", **images)
        _plot({k: v for k, v in record["attacks"].items() if v.get("status") == "success"},
              args.out_dir / "rmse_vs_queries.png")
        ok = all(v.get("status") == "success" for v in record["attacks"].values())
        record["status"] = "success" if ok else "partial"
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")

        print(f"image {record['dataset_index']} (label {clean_label}); shared init used "
              f"{init_calls} queries, RMSE {record['initialization']['rmse']:.4f}")
        thr = "  ".join(f"q@{t:<5}" for t in RMSE_THRESHOLDS)
        print(f"{'attack':<17}{'label':<8}{'final RMSE':>11}{'L2':>8}{'queries':>9}  {thr}"
              f"  stop")
        for name, e in record["attacks"].items():
            if e["status"] == "error":
                print(f"{LABELS[name]:<17}error: {e['failure_reason']}")
                continue
            q = "  ".join(f"{str(v if v is not None else '-'):<7}"
                          for v in e["queries_to_rmse_threshold"].values())
            print(f"{LABELS[name]:<17}{clean_label}->{e['final_label']:<5}"
                  f"{e['final_rmse']:>11.4f}{e['final_l2']:>8.3f}"
                  f"{e['total_base_evaluations']:>9}  {q}  {e.get('stop_reason', '-')}")
        print("q@t = queries to first reach RMSE <= t (option 1); "
              "final RMSE at the budget (option 2)")
        print(f"saved {record_path}")
        return 0 if ok else 1
    except Exception as exc:
        record.update({"status": "error", "failure_reason": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()})
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
        print(f"Comparison smoke test error; details saved to {record_path}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
