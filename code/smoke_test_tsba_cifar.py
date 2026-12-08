"""Run one-image CIFAR-10 TSBA harness check (not a paper experiment).

Uses the TSBA settings of the revised manuscript (TSBAParams() defaults) with the
8x8 low-frequency DCT block per channel (ratio 0.25 of the 32x32 side).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.datasets import CIFAR10

from cifar10_resnet20_factory import build_model, _predictor
from initialization import find_initial_adversarial
from metrics import l2_distance, rmse
from query_oracle import CountingOracle
from subspace import DCTSubspace
from tsba import TSBAParams, run_tsba


SETTINGS = {
    "initial_sigma": 1.0,
    "max_initialization_attempts": 12,
    "query_cap": 1000,
    "dct_low_frequency_shape": [8, 8],
    "seed": 0,
}


def _load_row(path: Path) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"smoke test expects exactly one manifest row, found {len(rows)}")
    return rows[0]


def _save_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/cifar10_tsba_smoke"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=SETTINGS["seed"])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    record_path = args.out_dir / "smoke_result.json"
    image_path = args.out_dir / "smoke_images.npz"
    record = {
        "status": "started", "dataset": "CIFAR-10-test", "target": "cifar10_resnet20_smoke",
        "manifest": str(args.manifest.resolve()), "seed": args.seed,
        "settings": {**SETTINGS, "seed": args.seed}, "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "device": args.device,
        "initialization_base_evaluations": 0, "attack_base_evaluations": 0,
        "total_base_evaluations": 0, "verification_base_evaluations": 0,
    }
    clean = initial_adv = final_adv = None
    init = None
    predictor = None
    model_metadata = {}
    dataset_index = None
    try:
        row = _load_row(args.manifest)
        dataset_index = int(row["dataset_index"])
        dataset = CIFAR10(args.data_root, train=False, download=False)
        pil_image, true_label = dataset[dataset_index]
        clean = np.asarray(pil_image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        model, model_metadata = build_model(args.device)
        predictor = _predictor(model, args.device)
        clean_label = int(predictor(clean))
        record.update({
            "dataset_index": dataset_index, "true_label": int(true_label),
            "manifest_label": int(row["label_idx"]), "clean_label": clean_label,
            "model_metadata": model_metadata,
        })
        if clean.shape != (3, 32, 32) or not np.isfinite(clean).all():
            raise ValueError(f"invalid clean image shape or values: {clean.shape}")
        if float(clean.min()) < 0.0 or float(clean.max()) > 1.0:
            raise ValueError("clean image is outside [0,1]")
        if clean_label != int(true_label) or clean_label != int(row["label_idx"]):
            raise ValueError("manifest image is not correctly classified by the loaded target")

        init_calls = 0
        def counted_predict(image):
            nonlocal init_calls
            init_calls += 1  # Reserve/count before inference, including failed forwards.
            return predictor(image)

        try:
            init = find_initial_adversarial(
                clean, clean_label, counted_predict,
                seed=args.seed, initial_sigma=SETTINGS["initial_sigma"],
                max_attempts=SETTINGS["max_initialization_attempts"],
            )
            initial_adv = np.asarray(init.adversarial, dtype=np.float32)
            initialization_error = None
        except Exception as exc:
            initialization_error = f"{type(exc).__name__}: {exc}"
        record["initialization_base_evaluations"] = init_calls
        record["initialization_attempts"] = init.attempts if init is not None else init_calls
        record["initialization_sigma_used"] = init.sigma_used if init is not None else None
        record["initialization_failure"] = initialization_error
        if initial_adv is None:
            record.update({"status": "initialization_failed", "failure_reason": initialization_error,
                           "total_base_evaluations": init_calls})
            np.savez_compressed(image_path, clean=clean)
            _save_record(record_path, record)
            print(f"Initialization failed; details saved to {record_path}", file=sys.stderr)
            return 2

        oracle = CountingOracle(
            predictor, budget=SETTINGS["query_cap"], evaluations_per_call=1,
            initialization_evaluations=init_calls,
        )
        params = TSBAParams()
        subspace = DCTSubspace(32, 32, channels=3, low_h=8, low_w=8)
        attack_error = None
        try:
            result = run_tsba(clean, initial_adv, clean_label, oracle, subspace, params, args.seed)
            final_adv = np.asarray(result["adversarial"], dtype=np.float32)
        except Exception as exc:
            attack_error = f"{type(exc).__name__}: {exc}"
            result = None
            final_adv = initial_adv.copy()

        counts = oracle.counts
        if counts.base_model_evaluations > SETTINGS["query_cap"]:
            raise RuntimeError(
                f"query accounting exceeded cap: {counts.base_model_evaluations} > "
                f"{SETTINGS['query_cap']}"
            )
        if (result is not None and
                int(result.get("total_base_evaluations", -1)) != counts.base_model_evaluations):
            raise RuntimeError("TSBA result query count differs from the shared oracle")
        record.update({
            "attack_completed": result is not None,
            "attack_failure": attack_error,
            "attack_result": ({k: v for k, v in result.items() if k != "adversarial"}
                              if result is not None else None),
            "attack_base_evaluations": counts.base_model_evaluations - counts.initialization_evaluations,
            "total_base_evaluations": counts.base_model_evaluations,
        })
        if final_adv.shape != (3, 32, 32) or not np.isfinite(final_adv).all():
            raise ValueError("TSBA produced an invalid adversarial array")
        if float(final_adv.min()) < 0.0 or float(final_adv.max()) > 1.0:
            raise ValueError("TSBA output is outside [0,1]")
        record["verification_base_evaluations"] = 1
        final_label = int(predictor(final_adv))
        label_changed = final_label != clean_label
        success = result is not None and label_changed
        record.update({
            "final_label": final_label,
            "label_changed": label_changed,
            "success": success,
            "final_rmse": rmse(clean, final_adv),
            "final_l2": l2_distance(clean, final_adv),
            "verification_note": "independent final check; reported separately from the attack cap",
            "status": ("success" if success else
                       "attack_error" if result is None else "attack_failed"),
        })
        np.savez_compressed(image_path, clean=clean, initial_adversarial=initial_adv,
                            adversarial=final_adv)
        record["image_artifact"] = str(image_path.resolve())
        _save_record(record_path, record)
        print(f"{record['status']}: {clean_label} -> {final_label}; "
              f"RMSE={record['final_rmse']:.6f}, L2={record['final_l2']:.6f}; "
              f"queries={record['total_base_evaluations']}/{SETTINGS['query_cap']}")
        return 0 if record["success"] else 1
    except Exception as exc:
        record.update({"status": "error", "failure_reason": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc(), "dataset_index": dataset_index,
                       "model_metadata": model_metadata})
        if clean is not None:
            np.savez_compressed(image_path, clean=clean,
                                **({"initial_adversarial": initial_adv} if initial_adv is not None else {}),
                                **({"adversarial": final_adv} if final_adv is not None else {}))
        _save_record(record_path, record)
        print(f"Smoke test error; details saved to {record_path}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
