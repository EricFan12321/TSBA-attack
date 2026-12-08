#!/usr/bin/env python3
"""Prepare and split the ImageNet and CIFAR-10 data for the revised TSBA protocol
(TSBA_revised.docx, Section 4.1).

Each dataset is split ONCE, before any model is run, into two disjoint pools:
  <dataset>-calibration : images reserved for tuning TSBA-E settings (frozen afterwards)
  <dataset>-evaluation  : images from which the per-model evaluation sets are drawn
Split rule (reproducible): every image already used in pilot/smoke runs (--pilot-manifests)
goes to calibration; the remaining images are shuffled with
np.random.RandomState(--split-seed) and the first (calibration size - #pilot) of them
are added to calibration. Everything else is evaluation.

Output folders (under --dataset-dir):
  imagenet-{calibration,evaluation}/
      images/<wnid>/ILSVRC2012_val_*.JPEG   original files (copied)
      images_224_uint8.npy   (n,3,224,224): RGB, Resize(256, bilinear, antialias),
                             CenterCrop(224); /255 -> [0,1], bit-identical to ToTensor()
      labels.npy, index.csv  torchvision class index, wnid, class name, source SHA-256
  cifar10-{calibration,evaluation}/
      images_uint8.npy (n,3,32,32) native resolution; labels.npy; index.csv
  each folder: candidate_order_seed{S}.npy (permutation of local indices, used by
  select_from_prepared.py) and split_summary.json (rule, versions, SHA-256).
Evaluation folders get seeds --eval-seeds; calibration folders get --calibration-seed.
ImageNet orders use np.random.RandomState(S); CIFAR-10 orders use np.random.default_rng(S)
(the rules of select_images.py and select_cifar10.py).
"""
from __future__ import annotations

import argparse, csv, hashlib, io, json, pickle, platform, re, shutil, tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import scipy, scipy.io
import torch, torchvision
from PIL import Image
from torchvision import transforms

IMAGENET_TF = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),
])
VERSIONS = {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "pillow": PIL.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_indices(n, forced, n_calib, seed):
    forced = sorted(set(forced))
    if len(forced) > n_calib:
        raise SystemExit(f"{len(forced)} pilot images exceed the calibration size {n_calib}")
    rest = [i for i in range(n) if i not in set(forced)]
    extra = [rest[j] for j in np.random.RandomState(seed).permutation(len(rest))[:n_calib - len(forced)]]
    calib = sorted(forced + extra)
    evaluation = sorted(set(range(n)) - set(calib))
    return calib, evaluation


def write_split(folder: Path, role, images, labels, header, rows, local, seeds, perm_fn, extra):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / ("images_224_uint8.npy" if images.shape[-1] == 224 else "images_uint8.npy"),
            images[local])
    np.save(folder / "labels.npy", labels[local])
    with (folder / "index.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["local_index"] + header)
        for k, i in enumerate(local):
            wr.writerow([k] + rows[i])
    for s in seeds:
        np.save(folder / f"candidate_order_seed{s}.npy", perm_fn(s, len(local)))
    summary = dict(extra, role=role, n_images=len(local), order_seeds=seeds,
                   images_per_class_min_max=[int(np.bincount(labels[local]).min()),
                                             int(np.bincount(labels[local]).max())],
                   versions=VERSIONS,
                   created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    summary["sha256"] = {f.name: sha256_file(f) for f in sorted(folder.iterdir())
                         if f.suffix in {".npy", ".csv"}}
    (folder / "split_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def devkit_info(devkit_tar: Path):
    with tarfile.open(devkit_tar) as t:
        meta = scipy.io.loadmat(io.BytesIO(t.extractfile(
            "ILSVRC2012_devkit_t12/data/meta.mat").read()), squeeze_me=True)["synsets"]
        gt = t.extractfile("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt") \
              .read().decode().split()
    id2wnid, wnid2name = {}, {}
    for row in meta:
        if int(row[4]) == 0:
            id2wnid[int(row[0])] = str(row[1])
            wnid2name[str(row[1])] = str(row[2])
    return [id2wnid[int(x)] for x in gt], wnid2name


def imagenet(a, out_root: Path):
    root = Path(a.imagenet_root)
    wnids = sorted(d.name for d in root.iterdir() if d.is_dir())
    assert len(wnids) == 1000, f"expected 1000 class folders, found {len(wnids)}"
    w2i = {w: i for i, w in enumerate(wnids)}
    val_gt, wnid2name = devkit_info(Path(a.devkit))
    assert sorted(wnid2name) == wnids, "class folders do not match the devkit synsets"
    files = sorted((w, f.name) for w in wnids for f in (root / w).iterdir()
                   if f.is_file() and f.suffix.upper() == ".JPEG")
    n = len(files)
    images = np.empty((n, 3, 224, 224), dtype=np.uint8)
    labels = np.empty(n, dtype=np.int64)
    rows = []
    for i, (w, fname) in enumerate(files):
        p = root / w / fname
        with Image.open(p) as im:
            im = im.convert("RGB")
            ow, oh = im.size
            images[i] = IMAGENET_TF(im).numpy()
        if val_gt[int(fname.split("_")[-1].split(".")[0]) - 1] != w:
            raise SystemExit(f"{w}/{fname}: folder disagrees with the devkit ground truth")
        labels[i] = w2i[w]
        rows.append([f"{w}/{fname}", w, int(labels[i]), wnid2name[w], ow, oh, sha256_file(p)])

    pilot_ids = set()
    for m in a.pilot_manifests:
        pilot_ids |= set(re.findall(r"ILSVRC2012_val_\d{8}", Path(m).read_text()))
    name_to_i = {fname[:-5]: i for i, (_, fname) in enumerate(files)}
    forced = [name_to_i[x] for x in pilot_ids if x in name_to_i]
    calib, evaluation = split_indices(n, forced, a.imagenet_calib_size, a.split_seed)
    perm = lambda s, m: np.random.RandomState(s).permutation(m)
    header = ["filename", "wnid", "label_idx", "class_name", "orig_width", "orig_height", "source_sha256"]
    common = {"dataset": "ILSVRC2012 validation (local subset, 1 image per class)",
              "source_folder": str(a.imagenet_root), "split_seed": a.split_seed,
              "pilot_images_forced_to_calibration": sorted(pilot_ids),
              "devkit_label_check": "all labels match ILSVRC2012_validation_ground_truth.txt",
              "preprocessing": "PIL RGB; Resize(256, bilinear, antialias=True); CenterCrop(224); uint8",
              "order_rule": "np.random.RandomState(seed).permutation(n_images)"}
    out = {}
    for role, local, seeds in (("calibration", calib, [a.calibration_seed]),
                               ("evaluation", evaluation, a.eval_seeds)):
        folder = out_root / f"imagenet-{role}"
        for i in local:
            dst = folder / "images" / files[i][0] / files[i][1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / files[i][0] / files[i][1], dst)
        out[role] = write_split(folder, role, images, labels, header, rows, local, seeds, perm,
                                dict(common, n_pilot_images=len(forced) if role == "calibration" else 0))
    assert not set(calib) & set(evaluation)
    return {k: v["n_images"] for k, v in out.items()}


def cifar10(a, out_root: Path):
    root = Path(a.cifar_root)
    with (root / "test_batch").open("rb") as f:
        d = pickle.load(f, encoding="latin1")
    with (root / "batches.meta").open("rb") as f:
        classes = pickle.load(f, encoding="latin1")["label_names"]
    x = np.asarray(d["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    y = np.asarray(d["labels"], dtype=np.int64)
    tv = torchvision.datasets.CIFAR10(str(root.parent), train=False, download=False)
    assert np.array_equal(tv.data.transpose(0, 3, 1, 2), x) and np.array_equal(np.array(tv.targets), y)
    rows = [[i, int(y[i]), classes[y[i]], d["filenames"][i]] for i in range(len(y))]
    calib, evaluation = split_indices(len(y), [], a.cifar_calib_size, a.split_seed)
    perm = lambda s, m: np.random.default_rng(s).permutation(m)
    common = {"dataset": "CIFAR-10 test set", "source_folder": str(a.cifar_root),
              "split_seed": a.split_seed, "identical_to_torchvision_CIFAR10_test": True,
              "preprocessing": "none (native 32x32); uint8",
              "order_rule": "np.random.default_rng(seed).permutation(n_images)"}
    out = {}
    for role, local, seeds in (("calibration", calib, [a.calibration_seed]),
                               ("evaluation", evaluation, a.eval_seeds)):
        out[role] = write_split(out_root / f"cifar10-{role}", role, x, y,
                                ["test_index", "label_idx", "class_name", "source_filename"],
                                rows, local, seeds, perm, common)
    assert not set(calib) & set(evaluation)
    return {k: v["n_images"] for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--imagenet-root", required=True, help="folder of <wnid>/ILSVRC2012_val_*.JPEG")
    p.add_argument("--devkit", required=True, help="ILSVRC2012_devkit_t12.tar(.gz)")
    p.add_argument("--cifar-root", required=True, help="cifar-10-batches-py folder")
    p.add_argument("--dataset-dir", required=True, help="where the four split folders are written")
    p.add_argument("--pilot-manifests", nargs="*", default=[],
                   help="files listing images already used in pilot runs (forced to calibration)")
    p.add_argument("--imagenet-calib-size", type=int, default=150)
    p.add_argument("--cifar-calib-size", type=int, default=1000)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--calibration-seed", type=int, default=100)
    a = p.parse_args()
    out = Path(a.dataset_dir)
    print("imagenet:", imagenet(a, out))
    print("cifar10:", cifar10(a, out))


if __name__ == "__main__":
    main()
