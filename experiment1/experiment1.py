import os
import sys
import json
import torch
import numpy as np
import torchvision.transforms as transforms
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader, Subset

from foolbox.models import PyTorchModel
from foolbox.attacks import (
    HopSkipJumpAttack,
    BoundaryAttack,
    LinearSearchBlendedUniformNoiseAttack,
)

# ===== Import your TSBA =====
from attacks.TSBA import TSBABoundaryAttack

from utilities.utilities import (
    NormalizedModel,
    filter_correct_imagenet_images,
    evaluate_model_accuracy,
    run_attack_and_collect_stats,
)

# ============================================================
# Device setup
# ============================================================
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

print("=" * 60)
print(f"Running on device: {device}")
if use_cuda:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("=" * 60)

torch.manual_seed(0)
np.random.seed(0)
if use_cuda:
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True

# ============================================================
# Dataset (ImageNet)
# ============================================================
imagenet_root = "./data"

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

testset = ImageNet(root=imagenet_root, split="val", transform=transform)

# Use subset for speed (important)
num_images = 5 #200
subset = Subset(testset, list(range(num_images)))

testloader = DataLoader(
    subset,
    batch_size=1,
    shuffle=True,
    num_workers=2,
)

# ============================================================
# Model
# ============================================================
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

wrapped_model = NormalizedModel(model, mean, std)
wrapped_model.eval()

# Accuracy check
accuracy = evaluate_model_accuracy(testloader, wrapped_model, device)
print(f"Model Accuracy: {accuracy:.2f}%")

# ============================================================
# Filter correctly classified images
# ============================================================
images_filtered, labels_filtered = filter_correct_imagenet_images(
    testloader=testloader,
    wrapped_model=wrapped_model,
    k=10,   # ~100 images total
    device=device,
)

print("Filtered images:", images_filtered.shape)

# ============================================================
# Experiment config
# ============================================================
query_budgets = [50] #[500, 1000, 1500]
rmse_threshold = 0.5 # 0.05

# ============================================================
# Initialize attacks
# ============================================================
attack_ba = BoundaryAttack(steps=200) #(steps=2000)
attack_hsja = HopSkipJumpAttack(steps=10) #(steps=50)
attack_tsba = TSBABoundaryAttack(steps=20, subspace_dim=20) #(steps=200, subspace_dim=50)

# ============================================================
# Run experiments
# ============================================================
all_results = []

for query_budget in query_budgets:

    print("\n" + "=" * 60)
    print(f"Query Budget = {query_budget}")
    print("=" * 60)

    # -------- Boundary Attack --------
    ba_stats = run_attack_and_collect_stats(
        attack=attack_ba,
        attack_name="Boundary Attack",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_budget,
        rmse_threshold=rmse_threshold,
        device=device,
    )

    # -------- HSJA --------
    hsja_stats = run_attack_and_collect_stats(
        attack=attack_hsja,
        attack_name="HSJA",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_budget,
        rmse_threshold=rmse_threshold,
        device=device,
    )

    # -------- TSBA --------
    tsba_stats = run_attack_and_collect_stats(
        attack=attack_tsba,
        attack_name="TSBA",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_budget,
        rmse_threshold=rmse_threshold,
        device=device,
    )

    all_results.append({
        "budget": query_budget,
        "BA": ba_stats,
        "HSJA": hsja_stats,
        "TSBA": tsba_stats,
    })

# ============================================================
# Print final results (Table 1)
# ============================================================
print("\n" + "=" * 60)
print("FINAL RESULTS (TABLE 1)")
print("=" * 60)

for res in all_results:
    b = res["budget"]

    print(f"\nQuery Budget = {b}")

    print(f"Boundary Attack: "
          f"SR={res['BA']['success_rate']:.2f}, "
          f"MedianQ={res['BA']['median_queries']}")

    print(f"HSJA: "
          f"SR={res['HSJA']['success_rate']:.2f}, "
          f"MedianQ={res['HSJA']['median_queries']}")

    print(f"TSBA: "
          f"SR={res['TSBA']['success_rate']:.2f}, "
          f"MedianQ={res['TSBA']['median_queries']}")

# ============================================================
# Save results
# ============================================================
with open("results_table1.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\nResults saved to results_table1.json")








