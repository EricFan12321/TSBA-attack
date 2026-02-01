# Purpose of this experiment: to prove our attack(LineWalker) is better(more queries-efficient) than other attacks(boundary attack, HSJA)
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torchvision
import torchvision.transforms as transforms

from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader, Subset
from foolbox.models import PyTorchModel
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack, LinearSearchBlendedUniformNoiseAttack
from attacks.LineWalkerAttack import LineWalkerAttack
from attacks.IBTA import IBTA
from utilities.utilities import (
    NormalizedModel,
    filter_correct_cifar10_images,
    filter_correct_imagenet_images,
    evaluate_model_accuracy,
    run_attack_and_collect_stats,
)


# ============================================================
# Device: CPU / GPU auto switch
# ============================================================
use_cuda = torch.cuda.is_available()          # ★ CHANGED
device = torch.device("cuda" if use_cuda else "cpu")  # ★ CHANGED

print("=" * 60)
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



#----------------------------------------Dataset------------------------------------------------------------------
# # CIFAR10-------------------------------------------------------------------
# batch_size = 256
# transform = transforms.ToTensor() # <-- Only unnormalized
# testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
# testloader = torch.utils.data.DataLoader(
#     testset,
#     batch_size=batch_size,
#     shuffle=False,
#     num_workers=0
# )

# # Normalization parameters for CIFAR-10-----------------------------------------
# mean = torch.tensor([0.4914, 0.4822, 0.4465]).reshape(1, 3, 1, 1)
# std = torch.tensor([0.2023, 0.1994, 0.2010]).reshape(1, 3, 1, 1)


# ImageNet-------------------------------------------------------------------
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

# # Choose only 100 images---------------------
num_images = 5000
subset = Subset(testset, list(range(num_images)))

testloader = DataLoader(
    subset,               #testset,                                       
    batch_size=1,
    shuffle=True,
    num_workers=2,
)



#----------------------------------------Model---------------------------------------------------------------------
# # Resnet20 for CIFAR-10----------------------------------------------------
# model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=True) # Load the public available pretrained resnet20 on cifar10

# # Evaluate accuracy of model ( Resnet20 for CIFAR-10: 92.59%; )------------------------------------
# accuracy = evaluate_model_accuracy(dataloader=testloader, wrapped_model=wrapped_model, device=device)
# print(f"Test Accuracy of loaded model: {accuracy:.2f}%")



# ResNet18 for ImageNet ----------------------------------------------------
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)  
model.eval()


# Normalization parameters for ImageNet-------------------
mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

# Including the normalization in the wrapping model
wrapped_model = NormalizedModel(model, mean, std)
wrapped_model.eval()


# Evaluate the accuracy of model --------Option 1(√)
accuracy = evaluate_model_accuracy(testloader, wrapped_model, device)
print(f"Test Accuracy of loaded model: {accuracy:.2f}%")

# Evaluate the accuracy of model --------Option 2
# correct = 0
# total = 0
# with torch.no_grad():
#     for images, labels in testloader:
#         images = images.to(device)
#         labels = labels.to(device)
#         preds = model(images).argmax(1)
#         correct += (preds == labels).sum().item()
#         total += labels.size(0)
# acc = 100.0 * correct / total
# print(f"ImageNet Top-1 Accuracy: {acc:.2f}%")

#--------------------------------------------Filter Images-------------------------------------------------------------
# Q1: What images should be used for generating adversarial examples?
# A1: The correctly classified images would be used for generating adversarial examples.
# Q2: How many images in CIFAR-10 and ImageNet should be used for generating adversarial examples?
# A2: 10 images per class for CIFAR10 and Imagenet

# # ------------------------------Filter Images(CIFAR10)---------------------------
# images_filtered, labels_filtered = filter_correct_cifar10_images(
#     testloader=testloader,
#     wrapped_model=wrapped_model,
#     k=100,
#     device=device,
# )

# # Test: select 1 correctly classified image -------------------------------------------------
# print("\n=== Selecting one images from the filtered images ===") 
# N = images_filtered.shape[0]
# idx = torch.randint(0, N, (1,)) # Random integer in [0, N-1]
# images_filtered = images_filtered[idx]  # This will have shape [1, 3, H, W]
# labels_filtered = labels_filtered[idx]
# print("imag_single shape:", images_filtered.shape)
# print("label_single shape:", labels_filtered.shape)                                                       
# print("Original label:", labels_filtered.tolist())

# #------------------------------Filter Images(Imagenet)---------------------------
images_filtered, labels_filtered = filter_correct_imagenet_images(
    testloader=testloader,
    wrapped_model=wrapped_model,
    k=2,          # 每个类别最多取 1 张，直到收集到 k 个不同类别的正确样本为止。
    device=device,
)
print("The shape of filtered images:", images_filtered.shape)
print("The shape of filtered labels:", labels_filtered.shape)
#----------------------------------------Run Attacks------------------------------------------------------------

# ============================================================
# Experiment config
# ============================================================
# # CIFAR10 ---------
# max_queries = 500
# rmse_threshold = 0.1     

# Imagenet---------
max_queries = [200, 400, 600, 800, 1000]
rmse_threshold = 0.05     # 你之后可以 sweep：0.01 / 0.05 / 0.1



# ============================================================
# Initialize attacks
# ============================================================
attack_ba = BoundaryAttack(steps=200)  # CIFAR10: steps= 300 Imagenet: steps= 2000
attack_hsja = HopSkipJumpAttack(steps=200)
# attack_lw = LineWalkerAttack(steps=2000, lambda_tangent=0.2, init_attack=LinearSearchBlendedUniformNoiseAttack(steps=300)) 
attack_ibta = IBTA(steps=200)

# ============================================================
# Run attacks and get statistics
# ============================================================
for query_buget in max_queries: 
    ba_stats = run_attack_and_collect_stats(
        attack=attack_ba,
        attack_name="Boundary Attack",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_buget,
        rmse_threshold=rmse_threshold,
        device=device,
        # save_adv_dir="outputs/adversarial/BoundaryAttack",
    )
    
    hsja_stats = run_attack_and_collect_stats(
        attack=attack_hsja,
        attack_name="HSJA",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_buget,
        rmse_threshold=rmse_threshold,
        device=device,
        # save_adv_dir="outputs/adversarial/HSJA",
    )
    ibta_stats = run_attack_and_collect_stats(
        attack=attack_ibta,
        attack_name="IBTA",
        images=images_filtered,
        labels=labels_filtered,
        wrapped_model=wrapped_model,
        query_budget=query_buget,
        rmse_threshold=rmse_threshold,
        device=device,
        # save_adv_dir="outputs/adversarial/HSJA",
    )


# lw_stats = run_attack_and_collect_stats(
#     attack=attack_lw,
#     attack_name="LineWalker",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
#     # save_adv_dir="outputs/adversarial/LineWalker",
# )

# # ============================================================
# # Final summary (dataset-level)
# # ============================================================
# print("\n=========== FINAL SUMMARY ===========")
# for stats in [ba_stats, hsja_stats, lw_stats]:
#     print(f"{stats['attack']}:")
#     print(f"  Success rate: {stats['success_rate'] * 100:.2f}%")
#     print(f"  Mean L2 (successful): {stats['mean_l2']:.4f}")
#     print(f"  Mean queries: {stats['mean_queries']:.1f}")
#     print("-----------------------------------")
# print("====================================")


# lambdas = [i * 0.5 for i in range(0, 11)]

# for lambda_ in lambdas: 
#     attack_lw = LineWalkerAttack(steps=2000, lambda_tangent=lambda_)
#     lw_stats = run_attack_and_collect_stats(
#     attack=attack_lw,
#     attack_name="LineWalker",
#     images=images_filtered,
#     labels=labels_filtered,
#     wrapped_model=wrapped_model,
#     max_queries=max_queries,
#     rmse_threshold=rmse_threshold,
#     device=device,
# )    
#     print("lambda value: ", lambda_)
#     print("\n=========== FINAL SUMMARY ===========")
#     print(f"{lw_stats['attack']}:")
#     print(f"  Success rate: {lw_stats['success_rate'] * 100:.2f}%")
#     print(f"  Mean L2 (successful): {lw_stats['mean_l2']:.4f}")
#     print(f"  Mean queries: {lw_stats['mean_queries']:.1f}")
#     print("====================================")







# Tests------------------------------------------------------------------------------------------------
# # Test 1: Test whether Boundary Attack & HSJA work: using 1 image
# Test 2: Test whether Boundary Attack & HSJA work: using image batch



# Results------------------------------------------------------------------------------------------------
# Result 1: show one image example to compare 3 different attacks---------------------
# Show 
# ---- 1 original image, 
# ---- 3 adversarial images generated by 3 different attacks, 
# ---- 3 perturbations,
# ---- the L2 norm values 
# ---- the original label, and the predicted label of the adversarial image

# # ============================================================
# # Save clean images
# # ============================================================
# clean_dir = "outputs/clean"

# for i in range(images_filtered.shape[0]):
#     img = images_filtered[i]
#     label = labels_filtered[i].item()

#     save_path = f"{clean_dir}/img_{i:03d}_label_{label}.png"
#     save_tensor_image(img, save_path)



# Result 2: 
# given a fixed query budget, l2 threshold for successfully attacked
# (1) Return the mean number of queries over successfully attacked examples
# (2) return average L2 perturbations over successfully attacked examples
# test1: test on the single image with boundary attack & HSJA attack (untargeted attack)





