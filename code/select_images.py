#!/usr/bin/env python3
"""Select correctly classified ImageNet (ILSVRC-2012) validation images per target model.

Protocol (follows ADBA, AAAI 2025: "randomly select 1,000 correctly classified images
... for each model"):
  1. Shuffle the 50,000 validation images with a fixed seed.
  2. For each target model independently, walk through that shuffled order and keep the
     first N images the model classifies correctly.
  3. Save a manifest (CSV) per model plus a JSON summary, so every attack (ours and all
     baselines) runs on exactly the same images, and anyone can reproduce the selection.

Because all models use the SAME shuffled order, their manifests overlap heavily; the
script also reports the size of the intersection across models (useful as a shared-set
robustness check).

Requirements: torch, torchvision (the ADBA paper used torch 2.3.0 / torchvision 0.18.0),
numpy, scipy (torchvision needs scipy to parse the ImageNet devkit).

ImageNet layout: --imagenet-root must contain ILSVRC2012_devkit_t12.tar.gz and
ILSVRC2012_img_val.tar (torchvision unpacks them on first use), or an already
unpacked `val/` folder with `meta.bin`.

Examples
--------
  # main run, all six models; the default cohort is 200 per target
  python select_images.py --imagenet-root /data/imagenet --seed 0

  # extra draw for a variance check on one model
  python select_images.py --imagenet-root /data/imagenet --seed 1 --models resnet50

  # re-check an existing manifest (every image must still be classified correctly)
  python select_images.py --imagenet-root /data/imagenet --seed 0 --verify
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import ImageNet

# Weight files used by ADBA (AAAI 2025). The script picks the torchvision weights enum
# member whose download URL contains this stem, so no V1/V2 guessing is needed.
EXPECTED_WEIGHTS = {
    "vgg19": "vgg19-dcbb9e9d",
    "resnet50": "resnet50-11ad3fa6",
    "inception_v3": "inception_v3_google-0cc3c7bd",
    "vit_b_32": "vit_b_32-d86f8d99",
    "densenet161": "densenet161-8d451a50",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc",
}


class Normalized(torch.nn.Module):
    """Wraps a classifier so it takes images in [0, 1] (the space attacks work in)."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def resolve_weights(name: str):
    stem = EXPECTED_WEIGHTS[name]
    enum_cls = models.get_model_weights(name)
    for w in enum_cls:
        if stem in w.url:
            return w
    avail = [(w.name, w.url) for w in enum_cls]
    raise SystemExit(f"No torchvision weights for '{name}' match '{stem}'. Available: {avail}")


def build_model(name: str, device: torch.device):
    w = resolve_weights(name)
    net = models.get_model(name, weights=w)
    meta = w.transforms()
    model = Normalized(net, list(meta.mean), list(meta.std)).to(device).eval()
    return model, w


def build_transform(preproc: str):
    # Frozen experiment protocol: resize shorter edge to 256, center crop to 224.
    if preproc == "resize256_crop224":
        steps = [transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR,
                                    antialias=True), transforms.CenterCrop(224)]
    else:
        raise ValueError(f"Unsupported frozen ImageNet preprocessing: {preproc}")
    return transforms.Compose(steps + [transforms.ToTensor()])


@torch.no_grad()
def iter_predictions(model, dataset, order, batch_size, num_workers, device):
    """Yield (dataset_index, true_label, predicted_label) following `order` exactly."""
    chunk = batch_size * 10
    for start in range(0, len(order), chunk):
        idxs = [int(i) for i in order[start:start + chunk]]
        loader = DataLoader(Subset(dataset, idxs), batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=device.type == "cuda")
        pos = 0
        for x, y in loader:
            pred = model(x.to(device, non_blocking=True)).argmax(1).cpu()
            for j in range(len(y)):
                yield idxs[pos + j], int(y[j]), int(pred[j])
            pos += len(y)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(path: Path, rows, names, wnids):
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rank", "filename", "label_idx", "wnid", "pred_idx"])
        for rank, (idx, label, pred) in enumerate(rows, start=1):
            wr.writerow([rank, names[idx], label, wnids[label], pred])


def read_manifest(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def select_for_model(name, dataset, names, wnids, perm, args, device, out_dir):
    model, w = build_model(name, device)
    chosen, examined = [], 0
    for idx, label, pred in iter_predictions(model, dataset, perm, args.batch_size,
                                             args.num_workers, device):
        examined += 1
        if pred == label:
            chosen.append((idx, label, pred))
            if len(chosen) == args.n:
                break
    if len(chosen) < args.n:
        raise SystemExit(f"{name}: only {len(chosen)} correct images in the whole set.")

    manifest = out_dir / f"{name}.csv"
    write_manifest(manifest, chosen, names, wnids)
    summary = {
        "model": name,
        "weights_enum": f"{type(w).__name__}.{w.name}",
        "weights_url": w.url,
        "seed": args.seed,
        "preprocessing": args.preproc,
        "n_selected": len(chosen),
        "n_examined": examined,
        # Approximate clean accuracy (the sample stops once N correct images are found).
        "approx_clean_accuracy": round(len(chosen) / examined, 4),
        "imagenet_val_size": len(dataset),
        "batch_size": args.batch_size,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "python": platform.python_version(),
        "device": str(device),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": sha256_of(manifest),
    }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{name}] kept {len(chosen)} / examined {examined} "
          f"(~{summary['approx_clean_accuracy']:.1%} clean acc) -> {manifest}")


def verify_model(name, dataset, names, args, device, out_dir):
    manifest = out_dir / f"{name}.csv"
    rows = read_manifest(manifest)
    name_to_idx = {n: i for i, n in enumerate(names)}
    order = [name_to_idx[r["filename"]] for r in rows]
    model, _ = build_model(name, device)
    bad = 0
    for r, (idx, label, pred) in zip(rows, iter_predictions(
            model, dataset, order, args.batch_size, args.num_workers, device)):
        if label != int(r["label_idx"]) or pred != label or pred != int(r["pred_idx"]):
            bad += 1
    status = "OK" if bad == 0 else f"{bad} MISMATCHES"
    print(f"[{name}] verify {len(rows)} images: {status}")
    return bad == 0


def report_intersection(out_dir: Path, models_run):
    sets = {m: {r["filename"] for r in read_manifest(out_dir / f"{m}.csv")} for m in models_run}
    inter = set.intersection(*sets.values()) if sets else set()
    report = {
        "models": list(sets),
        "per_model_size": {m: len(s) for m, s in sets.items()},
        "intersection_size": len(inter),
    }
    (out_dir / "intersection_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "intersection_filenames.txt").write_text("\n".join(sorted(inter)) + "\n")
    print(f"Images correctly classified by ALL {len(sets)} models within the manifests: {len(inter)}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--imagenet-root", required=True)
    p.add_argument("--out-dir", default="manifests")
    p.add_argument("--seed", type=int, default=0, help="fix this BEFORE running any attack")
    p.add_argument("--n", type=int, default=200, help="correctly classified images per model")
    p.add_argument("--models", nargs="+", default=list(EXPECTED_WEIGHTS), choices=list(EXPECTED_WEIGHTS))
    p.add_argument("--preproc", default="resize256_crop224", choices=["resize256_crop224"])
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verify", action="store_true", help="re-check existing manifests instead of selecting")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    dataset = ImageNet(args.imagenet_root, split="val", transform=build_transform(args.preproc))
    names = [Path(p).name for p, _ in dataset.samples]
    wnids = dataset.wnids
    perm = np.random.RandomState(args.seed).permutation(len(dataset))
    out_dir = Path(args.out_dir) / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify:
        ok = all([verify_model(m, dataset, names, args, device, out_dir) for m in args.models])
        raise SystemExit(0 if ok else 1)

    for m in args.models:
        select_for_model(m, dataset, names, wnids, perm, args, device, out_dir)
    if len(args.models) > 1:
        report_intersection(out_dir, args.models)


if __name__ == "__main__":
    main()
