#!/usr/bin/env python3
"""Per-model image selection on the split folders built by prepare_datasets.py
(TSBA_revised.docx, Section 4.1).

Evaluation: for each target model and seed, walk <dataset>-evaluation's
candidate_order_seed{S}.npy and keep the first --n images the model classifies
correctly (ADBA protocol; selection is separate per model).
Calibration: walk <dataset>-calibration's candidate_order_seed{C}.npy and keep the first
--calib-n images the calibration model classifies correctly. The two pools are disjoint
by construction (checked again here via the source file / test index).

Outputs: <folder>/selected/seed{S}/{model}.csv|.npz|.summary.json
  .npz holds x (n,C,H,W) uint8 [divide by 255], y, local_index.

Examples (from the project folder):
  python code/select_from_prepared.py imagenet
  python code/select_from_prepared.py cifar10 --factory cifar10_resnet20_factory:factory \
         --target cifar10_resnet20
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib, json, platform, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_images import EXPECTED_WEIGHTS, build_model  # noqa: E402


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Pool:
    def __init__(self, folder: Path):
        self.dir = folder
        npy = next(f for f in ("images_224_uint8.npy", "images_uint8.npy") if (folder / f).exists())
        self.images = np.load(folder / npy, mmap_mode="r")
        self.labels = np.load(folder / "labels.npy")
        with (folder / "index.csv").open() as f:
            r = list(csv.reader(f))
        self.header, self.rows = r[0][1:], {int(x[0]): x[1:] for x in r[1:]}
        self.key = 0  # first column after local_index identifies the source image
        # Images that must never be selected (e.g. used in preliminary runs): excluded.csv
        ex = folder / "excluded.csv"
        self.excluded = set()
        if ex.exists():
            with ex.open() as f:
                self.excluded = {int(r["local_index"]) for r in csv.DictReader(f)}

    def order(self, seed):
        return np.load(self.dir / f"candidate_order_seed{seed}.npy")

    def source_ids(self):
        return {v[self.key] for v in self.rows.values()}


@torch.no_grad()
def first_correct(model, pool: Pool, order, n, batch_size, device):
    chosen, examined = [], 0
    order = [i for i in order if int(i) not in pool.excluded]
    for start in range(0, len(order), batch_size):
        idx = [int(i) for i in order[start:start + batch_size]]
        x = torch.from_numpy(np.ascontiguousarray(pool.images[idx])).to(device).float().div_(255.0)
        pred = model(x).argmax(1).cpu().numpy()
        for i, p in zip(idx, pred):
            examined += 1
            if int(p) == int(pool.labels[i]):
                chosen.append((i, int(pool.labels[i]), int(p)))
                if len(chosen) == n:
                    return chosen, examined
    return chosen, examined


def write_outputs(pool: Pool, seed, name, chosen, extra):
    out = pool.dir / "selected" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    csv_p, npz_p = out / f"{name}.csv", out / f"{name}.npz"
    with csv_p.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rank", "local_index"] + pool.header + ["pred_idx"])
        for r, (i, _, p) in enumerate(chosen, 1):
            wr.writerow([r, i] + pool.rows[i] + [p])
    idx = np.array([c[0] for c in chosen], dtype=np.int64)
    np.savez(npz_p, x=pool.images[idx], y=pool.labels[idx], local_index=idx)
    s = dict(extra, pool=pool.dir.name, seed=seed, n_selected=len(chosen),
             excluded_local_indices=sorted(pool.excluded),
             torch=torch.__version__, torchvision=torchvision.__version__,
             python=platform.python_version(),
             created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
             manifest_sha256=sha256(csv_p), npz_sha256=sha256(npz_p))
    (out / f"{name}.summary.json").write_text(json.dumps(s, indent=2))


def select(model, pool, seed, n, name, a, extra):
    chosen, examined = first_correct(model, pool, pool.order(seed), n, a.batch_size, torch.device(a.device))
    if len(chosen) < n:
        raise SystemExit(f"{pool.dir.name} {name} seed {seed}: only {len(chosen)} correct images")
    write_outputs(pool, seed, name, chosen,
                  dict(extra, n_examined=examined, approx_clean_accuracy=round(n / examined, 4)))
    print(f"[{pool.dir.name} {name} seed{seed}] {n} kept / {examined} examined")


def check_disjoint(ev: Pool, ca: Pool):
    both = ev.source_ids() & ca.source_ids()
    if both:
        raise SystemExit(f"calibration and evaluation pools overlap: {sorted(both)[:5]}")


def run_imagenet(a):
    d = Path(a.dataset_dir)
    ev, ca = Pool(d / "imagenet-evaluation"), Pool(d / "imagenet-calibration")
    check_disjoint(ev, ca)
    jobs = [(m, s) for m in a.models for s in a.eval_seeds] + \
           [("resnet50", s) for s in a.extra_resnet50_seeds if s not in a.eval_seeds]
    for name, seed in jobs:
        model, w = build_model(name, torch.device(a.device))
        select(model, ev, seed, a.n, name, a, dict(model=name, weights_url=w.url, role="evaluation"))
        del model
    if a.calib_n > 0:
        model, w = build_model(a.calib_model, torch.device(a.device))
        select(model, ca, a.calibration_seed, a.calib_n, a.calib_model, a,
               dict(model=a.calib_model, weights_url=w.url, role="calibration"))


def run_cifar10(a):
    d = Path(a.dataset_dir)
    ev, ca = Pool(d / "cifar10-evaluation"), Pool(d / "cifar10-calibration")
    check_disjoint(ev, ca)
    mod, _, fn = a.factory.partition(":")
    model, meta = getattr(importlib.import_module(mod), fn)(a.device)
    model = model.to(a.device).eval()
    extra = dict(target=a.target, factory=a.factory, factory_metadata=meta)
    for s in a.eval_seeds:
        select(model, ev, s, a.n, a.target, a, dict(extra, role="evaluation"))
    if a.calib_n > 0:
        select(model, ca, a.calibration_seed, a.calib_n, a.target, a, dict(extra, role="calibration"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="dataset", required=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    for name in ("imagenet", "cifar10"):
        q = sub.add_parser(name)
        q.add_argument("--dataset-dir", default="dataset")
        q.add_argument("--n", type=int, default=200)
        q.add_argument("--calibration-seed", type=int, default=100)
        q.add_argument("--calib-n", type=int, default=50, help="paper leaves [N] open; 0 skips")
        q.add_argument("--batch-size", type=int, default=50)
        q.add_argument("--device", default=dev)
    q = sub.choices["imagenet"]
    q.add_argument("--models", nargs="+", default=list(EXPECTED_WEIGHTS), choices=list(EXPECTED_WEIGHTS))
    q.add_argument("--eval-seeds", type=int, nargs="+", default=[0])
    q.add_argument("--extra-resnet50-seeds", type=int, nargs="*", default=[1, 2])
    q.add_argument("--calib-model", default="resnet50", choices=list(EXPECTED_WEIGHTS))
    q = sub.choices["cifar10"]
    q.add_argument("--factory", required=True, help="module:function returning (model, metadata)")
    q.add_argument("--target", required=True)
    q.add_argument("--eval-seeds", type=int, nargs="+", default=[0])
    a = p.parse_args()
    torch.manual_seed(0)
    (run_imagenet if a.dataset == "imagenet" else run_cifar10)(a)


if __name__ == "__main__":
    main()
