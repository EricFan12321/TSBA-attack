"""Target-model factory for the six standard ImageNet torchvision checkpoints."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torchvision import models, transforms
from torchvision.datasets import ImageNet

WEIGHT_STEMS = {
    "vgg19": "vgg19-dcbb9e9d",
    "resnet50": "resnet50-11ad3fa6",
    "inception_v3": "inception_v3_google-0cc3c7bd",
    "vit_b_32": "vit_b_32-d86f8d99",
    "densenet161": "densenet161-8d451a50",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc",
}


class Normalized(torch.nn.Module):
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, images):
        return self.net((images - self.mean) / self.std)


def build_target(target_name: str, device: str):
    if target_name not in WEIGHT_STEMS:
        raise ValueError(
            f"{target_name!r} is not a standard torchvision ImageNet target; "
            "use a custom factory for robust and CIFAR-10 checkpoints"
        )
    weights_enum = models.get_model_weights(target_name)
    weights = next((item for item in weights_enum if WEIGHT_STEMS[target_name] in item.url), None)
    if weights is None:
        raise RuntimeError(f"configured weight URL stem not available for {target_name}")
    net = models.get_model(target_name, weights=weights)
    metadata = weights.transforms()
    model = Normalized(net, list(metadata.mean), list(metadata.std)).to(device).eval()
    checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    checkpoint_hash = None
    if checkpoint_path.exists():
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoint_hash = digest.hexdigest()

    def predict_batch(images: list[np.ndarray]) -> list[int]:
        if not images:
            return []
        batch = torch.from_numpy(np.stack(images).astype(np.float32, copy=False)).to(device)
        with torch.no_grad():
            logits = model(batch)
        return [int(value) for value in logits.argmax(dim=1).cpu().tolist()]

    def predict_one(image: np.ndarray) -> int:
        return predict_batch([image])[0]

    image_transforms = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    dataset_cache: dict[str, tuple[ImageNet, dict[str, int]]] = {}

    def load_example(row: dict, data_root: Path):
        root_key = str(Path(data_root).resolve())
        if root_key not in dataset_cache:
            dataset = ImageNet(root_key, split="val", transform=image_transforms)
            name_to_index = {Path(filename).name: i for i, (filename, _) in enumerate(dataset.samples)}
            dataset_cache[root_key] = (dataset, name_to_index)
        dataset, name_to_index = dataset_cache[root_key]
        filename = row.get("filename")
        if filename not in name_to_index:
            raise KeyError(f"manifest image not found in ImageNet validation set: {filename}")
        image, label = dataset[name_to_index[filename]]
        return image.numpy(), int(label)

    model_metadata = {
        "target": target_name,
        "weights_enum": f"{type(weights).__name__}.{weights.name}",
        "weights_url": weights.url,
        "checkpoint_sha256": checkpoint_hash,
        "weight_url_stem": WEIGHT_STEMS[target_name],
        "input_range": [0.0, 1.0],
        "normalization": {"mean": list(metadata.mean), "std": list(metadata.std)},
        "imagenet_preprocessing": "resize256_center_crop224_bilinear_antialias",
        "torch": torch.__version__,
    }
    return predict_one, model_metadata, 1, load_example, predict_batch
