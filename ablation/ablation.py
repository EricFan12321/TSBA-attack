import torch
import numpy as np
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

from attacks.TSBA import TSBABoundaryAttack
from utilities.utilities import (
    NormalizedModel,
    filter_correct_imagenet_images,
    run_attack_and_collect_stats,
)

# ============================================================
# Device
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# Dataset
# ============================================================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

testset = ImageNet(root="./data", split="val", transform=transform)

subset = Subset(testset, list(range(100)))
testloader = DataLoader(subset, batch_size=1, shuffle=True)

# ============================================================
# Model
# ============================================================
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device)
model.eval()

mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1,3,1,1).to(device)
std  = torch.tensor([0.229, 0.224, 0.225]).reshape(1,3,1,1).to(device)

wrapped_model = NormalizedModel(model, mean, std).eval()

# ============================================================
# Filter images
# ============================================================
images_filtered, labels_filtered = filter_correct_imagenet_images(
    testloader,
    wrapped_model,
    k=5,
    device=device,
)

print("Filtered images:", images_filtered.shape)

# ============================================================
# Experiment settings
# ============================================================
query_budget = 1000
rmse_threshold = 0.05

# ============================================================
# Define ablation variants
# ============================================================
variants = {
    "TSBA_full": dict(use_projection=True, use_tangent=True, use_subspace=True),
    "w/o Projection": dict(use_projection=False, use_tangent=True, use_subspace=True),
    "w/o Tangent": dict(use_projection=True, use_tangent=False, use_subspace=True),
    "w/o Subspace": dict(use_projection=True, use_tangent=True, use_subspace=False),
}

results = []

# ============================================================
# Run ablation
# ============================================================
for name, cfg in variants.items():

    print("\n==============================")
    print(f"Running: {name}")
    print("==============================")

    attack = TSBABoundaryAttack(
        steps=100,
        subspace_dim=50,
        **cfg
    )

    stats = run_attack_and_collect_stats(
        attack=attack,
        attack_name=name,
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_budget,
        rmse_threshold=rmse_threshold,
        device=device,
    )

    results.append(stats)

# ============================================================
# Print results
# ============================================================
print("\n=========== ABLATION RESULTS ===========")

for r in results:
    print(f"{r['attack']}: "
          f"ASR={r['success_rate']*100:.2f}% | "
          f"MedianQ={r['median_queries']}")

print("=======================================")
