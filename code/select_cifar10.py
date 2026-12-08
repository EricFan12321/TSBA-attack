"""Select fixed clean-correct CIFAR-10 images for a supplied target model.

The factory must be importable as `module:function`. It receives the device string
and returns a model accepting NCHW float tensors in [0,1], plus a metadata dict.
For randomized-smoothing targets, provide `base_evaluations_per_prediction` and a
deterministic, frozen prediction rule in that factory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10


def load_factory(spec: str):
    module_name, separator, attr = spec.partition(":")
    if not separator:
        raise ValueError("factory must be written module:function")
    return getattr(importlib.import_module(module_name), attr)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--factory", required=True, help="module:function model factory")
    p.add_argument("--target", required=True)
    p.add_argument("--out-dir", default="manifests/cifar10")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--download", action="store_true",
                   help="download CIFAR-10 into --data-root if it is missing")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.n <= 0 or args.n > 10000:
        p.error("--n must be in [1, 10000]")

    out = Path(args.out_dir) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / f"{args.target}.csv"
    dataset = CIFAR10(args.data_root, train=False, download=args.download,
                      transform=transforms.ToTensor())
    order = np.random.default_rng(args.seed).permutation(len(dataset)).tolist()
    factory = load_factory(args.factory)
    model, metadata = factory(args.device)
    model = model.to(args.device).eval()
    rows = []
    if args.verify:
        if not manifest.exists():
            p.error(f"manifest does not exist: {manifest}")
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        order = [int(r["dataset_index"]) for r in rows]

    chosen: list[tuple[int, int, int]] = []
    model.eval()
    with torch.no_grad():
        # Batches preserve the seeded order; only correct images are retained.
        cursor = 0
        while cursor < len(order) and (args.verify or len(chosen) < args.n):
            ids = order[cursor:cursor + args.batch_size]
            batch = Subset(dataset, ids)
            loader = DataLoader(batch, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers,
                                pin_memory=str(args.device).startswith("cuda"))
            batch_cursor = 0
            for images, labels in loader:
                predictions = model(images.to(args.device)).argmax(dim=1).cpu()
                for offset, (label, prediction) in enumerate(zip(labels, predictions)):
                    ds_index = ids[batch_cursor + offset]
                    label_i, pred_i = int(label), int(prediction)
                    if args.verify:
                        expected = rows[len(chosen)]
                        if int(expected["label_idx"]) != label_i or int(expected["pred_idx"]) != pred_i:
                            raise SystemExit(f"verification mismatch at dataset index {ds_index}")
                        chosen.append((ds_index, label_i, pred_i))
                    elif label_i == pred_i:
                        chosen.append((ds_index, label_i, pred_i))
                        if len(chosen) == args.n:
                            break
                batch_cursor += len(labels)
                if not args.verify and len(chosen) == args.n:
                    break
            cursor += len(ids)
    if not args.verify and len(chosen) < args.n:
        raise SystemExit(f"only {len(chosen)} clean-correct images found; requested {args.n}")

    if not args.verify:
        with manifest.open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["rank", "dataset_index", "label_idx", "class_name", "pred_idx"])
            for rank, (idx, label, pred) in enumerate(chosen, 1):
                wr.writerow([rank, idx, label, dataset.classes[label], pred])

    summary = {
        "dataset": "CIFAR-10-test", "target": args.target,
        "seed": args.seed, "n_selected": len(chosen), "random_permutation_seed": args.seed,
        "input_range": [0.0, 1.0], "input_shape": [3, 32, 32],
        "factory": args.factory, "factory_metadata": metadata,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "python": platform.python_version(), "device": args.device,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": sha256(manifest),
    }
    (out / f"{args.target}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.target}] {len(chosen)} clean-correct images -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
