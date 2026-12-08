"""Target factory that reads the prepared uint8 image pools under dataset/.

Runner contract (experiment_runner.py): build_target(name, device) returns
(predict_one, metadata, evaluations_per_query, load_example, predict_batch).

`load_example(row, data_root)` takes a row of a selection manifest written by
select_from_prepared.py (dataset/<ds>-evaluation/selected/seed<S>/<target>.csv)
and `data_root` = the pool folder (e.g. dataset/imagenet-evaluation). It returns
the CHW float32 image in [0,1] and the label stored in the pool.

Targets (Table 1): "resnet50" (torchvision, ImageNet) and "cifar10_resnet20"
(chenyaofo/pytorch-cifar-models, CIFAR-10).
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import numpy as np
import torch

TARGETS = ("resnet50", "cifar10_resnet20")
_pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_pool_lock = Lock()


def _pool(data_root) -> tuple[np.ndarray, np.ndarray]:
    root = Path(data_root).resolve()
    key = str(root)
    with _pool_lock:
        if key not in _pools:
            npy = next((root / f for f in ("images_224_uint8.npy", "images_uint8.npy")
                        if (root / f).exists()), None)
            if npy is None:
                raise FileNotFoundError(f"no prepared image array in {root}")
            _pools[key] = (np.load(npy, mmap_mode="r"), np.load(root / "labels.npy"))
    return _pools[key]


def load_example(row: dict, data_root):
    images, labels = _pool(data_root)
    index = int(row["local_index"])
    image = np.asarray(images[index], dtype=np.float32) / 255.0
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"expected CHW image, got shape {image.shape}")
    return image, int(labels[index])


def _batch_predictor(model: torch.nn.Module, device: str):
    def predict_batch(images: list[np.ndarray]) -> list[int]:
        if not images:
            return []
        batch = torch.from_numpy(np.stack(images).astype(np.float32, copy=False)).to(device)
        with torch.no_grad():
            return [int(v) for v in model(batch).argmax(dim=1).cpu().tolist()]
    return predict_batch


# Exact, batch-independent inference (revision of 2026-12-08).  PyTorch's default
# TF32 convolutions on Ampere/Ada GPUs and batch-size-dependent kernel choice made
# the label of a near-boundary image depend on which other queries shared its
# batch, so a point accepted as adversarial during an attack could fail the final
# check.  Full FP32, deterministic cuDNN kernels and one fixed batch shape for
# every model call make each query's label a function of that image alone.
FIXED_BATCH = 64
INFERENCE = {"precision": "float32", "tf32": False, "cudnn_deterministic": True,
             "cudnn_benchmark": False, "fixed_batch": FIXED_BATCH}


def _exact_inference() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


def _fixed_shape(predict_batch):
    """Run every call as batches of exactly FIXED_BATCH images (padded)."""
    def fixed(images):
        out = []
        for i in range(0, len(images), FIXED_BATCH):
            chunk = list(images[i:i + FIXED_BATCH])
            n = len(chunk)
            chunk += [chunk[0]] * (FIXED_BATCH - n)
            out += list(predict_batch(chunk))[:n]
        return out
    return fixed


def build_target(target_name: str, device: str):
    _exact_inference()
    predict_one, metadata, evals, loader, predict_batch = _build_target(target_name, device)
    predict_batch = _fixed_shape(predict_batch)
    metadata = dict(metadata, inference=INFERENCE)
    return (lambda image: predict_batch([image])[0]), metadata, evals, loader, predict_batch


def _build_target(target_name: str, device: str):
    if target_name == "resnet50":
        from torchvision_target_factory import build_target as tv_build
        predict_one, metadata, evals, _raw_loader, predict_batch = tv_build("resnet50", device)
        metadata = dict(metadata, data_source="prepared uint8 pool (dataset/imagenet-*)")
        return predict_one, metadata, evals, load_example, predict_batch
    if target_name == "cifar10_resnet20":
        from cifar10_resnet20_factory import build_model
        model, metadata = build_model(device)
        predict_batch = _batch_predictor(model, device)
        metadata = dict(metadata, target=target_name,
                        data_source="prepared uint8 pool (dataset/cifar10-*)")
        return (lambda image: predict_batch([image])[0]), metadata, 1, load_example, predict_batch
    raise ValueError(f"unknown target {target_name!r}; expected one of {TARGETS}")
