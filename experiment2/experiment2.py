# Q1: What is this experiment for?
# To test the attacks against 3 different robust models, and compare their performance
# Q2: What datasets do we use?
# Imagenet images
#---Option 1: 3 subdatasets that each model correctly classifies
#---Option 2: images that all 3 models correctly classify(√)

# Q3: What models do we use, and why?
# we use 3 different models from the robustbench library: 'Standard_R50', 'Engstrom2019Robustness',  'Salman2020Do_R50'

#Q4: what would the result look like?

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import torchvision.transforms as transforms
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader, Subset

from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from robustbench.utils import load_model

# ===== Your modules =====
from attacks.TSBA import TSBABoundaryAttack
from utilities.utilities import (
    NormalizedModel,
    evaluate_model_accuracy,
    run_attack_and_collect_stats,
    select_k_shared_correct_images,
)

# ============================================================
# Device
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print(f"Running on device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("=" * 60)

torch.manual_seed(0)
np.random.seed(0)
if device.type == "cuda":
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

# use subset for speed
num_images = 200
subset = Subset(testset, list(range(num_images)))

testloader = DataLoader(
    subset,
    batch_size=1,
    shuffle=True,
    num_workers=4,
)

# ============================================================
# Load Models (RobustBench)
# ============================================================
model_std = load_model('Standard_R50', dataset='imagenet', threat_model='Linf').to(device)
model_pgd = load_model('Engstrom2019Robustness', dataset='imagenet', threat_model='Linf').to(device)
model_rs  = load_model('Salman2020Do_R50', dataset='imagenet', threat_model='Linf').to(device)

model_std.eval()
model_pgd.eval()
model_rs.eval()

# ============================================================
# Normalization (CRITICAL)
# ============================================================
mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1,3,1,1).to(device)
std  = torch.tensor([0.229, 0.224, 0.225]).reshape(1,3,1,1).to(device)

wrapped_model_std = NormalizedModel(model_std, mean, std).eval()
wrapped_model_pgd = NormalizedModel(model_pgd, mean, std).eval()
wrapped_model_rs  = NormalizedModel(model_rs,  mean, std).eval()

# ============================================================
# Accuracy Check (Sanity)
# ============================================================
print("\n=========== VERIFYING MODEL ACCURACY ===========")

acc_std = evaluate_model_accuracy(testloader, wrapped_model_std, device)
acc_pgd = evaluate_model_accuracy(testloader, wrapped_model_pgd, device)
acc_rs  = evaluate_model_accuracy(testloader, wrapped_model_rs, device)

print(f"Standard Model Accuracy: {acc_std:.2f}%")
print(f"PGD Robust Model Accuracy: {acc_pgd:.2f}%")
print(f"RS Robust Model Accuracy: {acc_rs:.2f}%")

print("===============================================\n")

# ============================================================
# Select shared correctly classified images
# ============================================================
models = [wrapped_model_std, wrapped_model_pgd, wrapped_model_rs]

images_filtered, labels_filtered = select_k_shared_correct_images(
    loader=testloader,
    models=models,
    k=30,   # IMPORTANT: smaller is better
    device=device
)

print("Filtered images:", images_filtered.shape)

# ============================================================
# Initialize attacks
# ============================================================
attack_ba = BoundaryAttack(steps=2000)
attack_hsja = HopSkipJumpAttack(steps=100)

attack_tsba = TSBABoundaryAttack(
    steps=200,
    subspace_dim=50,
)

# ============================================================
# Experiment settings
# ============================================================
query_budget = 5000
rmse_threshold = 0.1

# ============================================================
# Run attacks
# ============================================================
def run_all(attacks_name, attack, model, model_name):
    return run_attack_and_collect_stats(
        attack=attack,
        attack_name=f"{attacks_name}_{model_name}",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=model,
        query_budget=query_budget,
        rmse_threshold=rmse_threshold,
        device=device,
    )

# Boundary Attack
ba_std = run_all("BA", attack_ba, wrapped_model_std, "std")
ba_pgd = run_all("BA", attack_ba, wrapped_model_pgd, "pgd")
ba_rs  = run_all("BA", attack_ba, wrapped_model_rs,  "rs")

# HSJA
hsja_std = run_all("HSJA", attack_hsja, wrapped_model_std, "std")
hsja_pgd = run_all("HSJA", attack_hsja, wrapped_model_pgd, "pgd")
hsja_rs  = run_all("HSJA", attack_hsja, wrapped_model_rs,  "rs")

# TSBA
tsba_std = run_all("TSBA", attack_tsba, wrapped_model_std, "std")
tsba_pgd = run_all("TSBA", attack_tsba, wrapped_model_pgd, "pgd")
tsba_rs  = run_all("TSBA", attack_tsba, wrapped_model_rs,  "rs")

# ============================================================
# Print Table 2 results
# ============================================================
print("\n=========== FINAL RESULTS (TABLE 2) ===========")

results = [
    ba_std, ba_pgd, ba_rs,
    hsja_std, hsja_pgd, hsja_rs,
    tsba_std, tsba_pgd, tsba_rs,
]

for r in results:
    print(f"{r['attack']}: "
          f"ASR={r['success_rate']*100:.2f}% | "
          f"MedianQ={r['median_queries']}")

print("===============================================")
