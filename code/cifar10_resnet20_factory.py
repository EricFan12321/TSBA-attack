"""Public CIFAR-10 ResNet20 target factory for the TSBA smoke test."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import scipy
import torch


REPOSITORY = "chenyaofo/pytorch-cifar-models"
SOURCE_REF = "master"
MODEL_ENTRY = "cifar10_resnet20"
CHECKPOINT_NAME = "cifar10_resnet20-4118986f.pt"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


class Normalized(torch.nn.Module):
    """Wrap a model trained on normalized CIFAR inputs; expose raw [0,1] pixels."""

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self.network = network
        self.register_buffer("mean", torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR10_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network((images - self.mean) / self.std)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = (p for p in root.rglob("*") if p.is_file()
             and ".git" not in p.parts and "__pycache__" not in p.parts
             and p.suffix != ".pyc")
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def build_model(device: str = "cpu"):
    """Return `(model, metadata)` using the public pretrained CIFAR10 ResNet20."""
    model = torch.hub.load(
        f"{REPOSITORY}:{SOURCE_REF}", MODEL_ENTRY,
        pretrained=True, trust_repo=True,
    )
    model = Normalized(model).to(device).eval()

    hub_dir = Path(torch.hub.get_dir())
    checkpoint = hub_dir / "checkpoints" / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Torch Hub loaded the model but expected checkpoint is missing: {checkpoint}"
        )
    source_dir = hub_dir / "chenyaofo_pytorch-cifar-models_master"
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Torch Hub source cache not found: {source_dir}")

    metadata = {
        "architecture": "CIFAR-10 ResNet20",
        "repository": f"https://github.com/{REPOSITORY}",
        "source_ref": SOURCE_REF,
        "source_revision": f"{SOURCE_REF} (identified by source_tree_sha256)",
        "source_tree_sha256": _tree_sha256(source_dir),
        "checkpoint_file": CHECKPOINT_NAME,
        "checkpoint_sha256": _sha256(checkpoint),
        "input_range": [0.0, 1.0],
        "input_shape": [3, 32, 32],
        "normalization": {"mean": list(CIFAR10_MEAN), "std": list(CIFAR10_STD)},
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
    }
    return model, metadata


def _predictor(model: torch.nn.Module, device: str):
    def predict(images):
        batch = torch.from_numpy(images[None].astype("float32", copy=False)).to(device)
        with torch.no_grad():
            return int(model(batch).argmax(dim=1).item())
    return predict


def factory(device: str = "cpu"):
    """Factory contract used by `select_cifar10.py` (model takes NCHW [0,1])."""
    return build_model(device)


def build_target(target_name: str, device: str):
    """Runner-compatible target adapter; included for easy scaffold reuse."""
    if target_name not in {"cifar10_resnet20", "cifar10_resnet20_smoke"}:
        raise ValueError(f"unsupported CIFAR smoke target: {target_name}")
    model, metadata = build_model(device)
    predict_one = _predictor(model, device)

    def load_example(row, data_root):
        import numpy as np
        from torchvision.datasets import CIFAR10

        dataset = CIFAR10(data_root, train=False, download=False)
        index = int(row["dataset_index"])
        image, label = dataset[index]
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return array, int(label)

    return predict_one, metadata, 1, load_example
