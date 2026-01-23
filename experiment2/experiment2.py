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
import torchvision
import torchvision.transforms as transforms


from foolbox.models import PyTorchModel
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from robustbench.utils import load_model
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader, Subset
from utilities.utilities import NormalizedModel, evaluate_model_accuracy, run_attack_and_collect_stats, select_k_shared_correct_images

# ============================================================
# Device: GPU 
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 60)
use_cuda = device.type == "cuda"
print(f"Running on device: {device}")
if use_cuda:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("GPU not available, using CPU only")
print("=" * 60)

torch.manual_seed(0)
if use_cuda:
    torch.cuda.manual_seed_all(0)

# (Optional but useful for CNNs on GPU)
if use_cuda:
    torch.backends.cudnn.benchmark = True

# ============================================================
# Dataset(Imagenet)
# ============================================================
imagenet_root = "./data"   # 指向包含 devkit 和 img_val 的目录
transform = transforms.Compose([
    transforms.Resize(256),        # Resize shorter side to 256
    transforms.CenterCrop(224),    # Crop to 224x224
    transforms.ToTensor(),
])
testset = ImageNet(
    root=imagenet_root,
    split="val",
    transform=transform,   
)

# Choose only 100 images---------------------
num_images = 100
subset = Subset(testset, list(range(num_images)))

testloader = DataLoader(
    subset,             #testset,                  
    batch_size=16,
    shuffle=False,
    num_workers=4,
)

# ============================================================
# Three Robust Models
# ============================================================
# Standard model
model_std    = load_model('Standard_R50', dataset='imagenet', threat_model='Linf')  
model_std = model_std.to(device)  
model_std.eval()

# Defense1:  (PGD / TRADES robust)
model_pgd    = load_model('Engstrom2019Robustness', dataset='imagenet', threat_model='Linf') 
model_pgd = model_pgd.to(device)  
model_pgd.eval()

# Defense2: (Randomized Smoothing robust)
model_rs = load_model('Salman2020Do_R50', dataset='imagenet', threat_model='Linf') 
model_rs = model_rs.to(device)  
model_rs.eval()


# ============================================================
# Verify Model Accuracy on ImageNet (Sanity Check)
# ============================================================
print("\n=========== VERIFYING MODEL ACCURACY ===========")
# Option 1(√)----------------------------------
acc_std = evaluate_model_accuracy(testloader, model_std, device)
acc_pgd = evaluate_model_accuracy(testloader, model_pgd, device)
acc_rs = evaluate_model_accuracy(testloader, model_rs, device)

print(f"Standard Model Accuracy (Top-1): {acc_std :.2f}%")
print(f"PGD Robust Model Accuracy (Top-1): {acc_pgd:.2f}%")
print(f"RS Robust Model Accuracy (Top-1): {acc_rs:.2f}%")




print("===============================================\n")


# # ============================================================
# # Filter Images(√)
# # ============================================================
models = [model_std, model_pgd, model_rs]
images_filtered, labels_filtered = select_k_shared_correct_images(
    loader=testloader,
    models=models,
    k=10,
    device=device
)
print("The shape of filtered images:", images_filtered.shape)
print("The shape of filtered labels:", labels_filtered.shape)



# ============================================================
# Initialize attacks
# ============================================================
attack_ba = BoundaryAttack(steps=2000)
attack_hsja = HopSkipJumpAttack(steps=2000)

# ============================================================
# Sanity check: verify attacks work with RobustBench models
# ============================================================
print("\n=========== VERIFYING ATTACK INITIALIZATION ===========")

# Foolbox wrapper (NO normalization here)
fmodel_std = PyTorchModel(
    model_std,
    bounds=(0, 1),
    device=device,
)

# Take a single clean image
x0 = images_filtered[0:1].to(device)   # shape [1, 3, 224, 224]
y0 = labels_filtered[0:1].to(device)

# ---- Boundary Attack ----
try:
    adv_ba = attack_ba(fmodel_std, x0, y0, epsilons=[None])
    print("[OK] BoundaryAttack successfully initialized and callable.")
except Exception as e:
    print("[FAIL] BoundaryAttack error:")
    print(e)

# ---- HSJA ----
try:
    adv_hsja = attack_hsja(fmodel_std, x0, y0, epsilons=[None])
    print("[OK] HopSkipJumpAttack successfully initialized and callable.")
except Exception as e:
    print("[FAIL] HopSkipJumpAttack error:")
    print(e)

print("===============================================\n")














# # Normalization parameters for ImageNet-----------------------------------------
# mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
# std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)


# # ============================================================
# # Experiment config
# # ============================================================
# max_queries = 1000
# rmse_threshold = 0.03     # 你之后可以 sweep：0.03 / 0.05 / 0.1




# # Wrap models 
# wrapped_model_std = NormalizedModel(model_std, mean, std)
# wrapped_model_std.eval()

# wrapped_model_pgd = NormalizedModel(model_pgd, mean, std)
# wrapped_model_pgd.eval()

# wrapped_model_rs = NormalizedModel(model_rs, mean, std)
# wrapped_model_rs.eval()






# # ============================================================
# # Run attacks and get statistics
# # ============================================================
# ba_stats_std = run_attack_and_collect_stats(
#     attack=attack_ba,
#     attack_name="BoundaryAttack_std",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model_std,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )
# ba_stats_pgd = run_attack_and_collect_stats(
#     attack=attack_ba,
#     attack_name="BoundaryAttack_pgd",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model_pgd,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )

# ba_stats_rs = run_attack_and_collect_stats(
#     attack=attack_ba,
#     attack_name="BoundaryAttack_rs",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model_rs,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )

# hsja_stats_std = run_attack_and_collect_stats(
#     attack=attack_hsja,
#     attack_name="HSJA_std",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model_std,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )

# hsja_stats_pgd = run_attack_and_collect_stats(
#     attack=attack_hsja,
#     attack_name="HSJA_pgd",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model_pgd,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )

# hsja_stats_rs = run_attack_and_collect_stats(
#     attack=attack_hsja,
#     attack_name="HSJA_rs",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model_rs,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )


# # ============================================================
# # Final summary (dataset-level)
# # ============================================================
# print("\n=========== FINAL SUMMARY ===========")
# for stats in [ba_stats_std, ba_stats_pgd, ba_stats_rs,
# hsja_stats_std, hsja_stats_pgd, hsja_stats_rs
# ]:
#     print(f"{stats['attack']}:")
#     print(f"  Success rate: {stats['success_rate'] * 100:.2f}%")
#     print(f"  Mean L2 (successful): {stats['mean_l2']:.4f}")
#     print(f"  Mean queries: {stats['mean_queries']:.1f}")
#     print("-----------------------------------")
# print("====================================")


# # =========== VERIFYING MODEL ACCURACY ===========Option 2(√)
# correct_std = 0
# correct_pgd = 0
# correct_rs = 0
# total = 0

# with torch.no_grad():
#     for images, labels in testloader:
#         images = images.to(device)
#         labels = labels.to(device)

#         # Standard model
#         preds_std = model_std(images).argmax(1)
#         correct_std += (preds_std == labels).sum().item()
#         total += labels.size(0)
        
#         # Defense1:  (PGD / TRADES robust)
#         preds_pgd = model_pgd(images).argmax(1)
#         correct_pgd  += (preds_pgd == labels).sum().item()

#         # Defense2: (Randomized Smoothing robust)
#         preds_rs = model_rs(images).argmax(1)
#         correct_rs  += (preds_rs == labels).sum().item()
        
# acc_std = 100.0 * correct_std  / total
# acc_pgd = 100.0 * correct_pgd / total
# acc_rs = 100.0 * correct_rs / total
# print(f"Standard Model Accuracy (Top-1): {acc_std :.2f}%")
# print(f"PGD Robust Model Accuracy (Top-1): {acc_pgd:.2f}%")
# print(f"RS Robust Model Accuracy (Top-1): {acc_rs:.2f}%")

