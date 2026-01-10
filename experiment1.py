# Purpose of this experiment: to prove our attack(LineWalker) is better(more queries-efficient) than other attacks(boundary attack, HSJA)
import torch
import torchvision
import torchvision.transforms as transforms


from foolbox.models import PyTorchModel
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from torchvision.datasets import ImageFolder
from core import NormalizedModel, run_attack_and_collect_stats



# Set device
device = torch.device("cpu")
torch.manual_seed(0)

# Insert Query Budget
# max_queries_ba   = 1000
# max_queries_hsja = 1000
max_queries = 1000
rmse_threshold = 0.03     # 你之后可以 sweep：0.03 / 0.05 / 0.1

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
transform = transforms.Compose([
    transforms.Resize(256),        # Resize shorter side to 256
    transforms.CenterCrop(224),    # Crop to 224x224
    transforms.ToTensor(),
])
imagenet_val_path = "./data/ILSVRC2012_img_val"
testset = ImageFolder(
    root=imagenet_val_path,
    transform=transform,
)
testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=1,
    shuffle=True,
    num_workers=0,
)

# Normalization parameters for ImageNet-----------------------------------------
mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)




#----------------------------------------Model---------------------------------------------------------------------
# # Resnet20 for CIFAR-10----------------------------------------------------
# model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=True) # Load the public available pretrained resnet20 on cifar10

# # Resnet50 for ImageNet--------------------------------------------------
# from torchvision.models import resnet50
# model = resnet50(pretrained=True)
# model = model.to(device)  # <-- Ensure model is on the correct device
# model.eval()
# fmodel = PyTorchModel(model, bounds=(0, 1))  # # Wrap with Foolbox

# ResNet18 for ImageNet -----------------------------------------------
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

# 
model = model.to(device)  
model.eval()
wrapped_model = NormalizedModel(model, mean, std)
wrapped_model.eval()


# # Evaluate accuracy of model ( Resnet20 for CIFAR-10: 92.59%; )------------------------------------
# correct = 0
# total = 0
# with torch.no_grad():
#     for images, labels in testloader:
#         predicted = wrapped_model(images).argmax(1)  
#         total += labels.size(0)
#         correct += (predicted == labels).sum().item()
# accuracy = 100 * correct / total
# print(f"Test Accuracy of loaded model: {accuracy:.2f}%")

#--------------------------------------------Filter Images-------------------------------------------------------------
# Q1: What images should be used for generating adversarial examples?
# A1: The correctly classified images would be used for generating adversarial examples.
# Q2: How many images in CIFAR-10 and ImageNet should be used for generating adversarial examples?
# A2: 10 images per class for CIFAR10 and Imagenet

# Case 1: select k images/each class (correctly classified)-------------------------------------
k =1    # number of images/class
images_filtered = []
labels_filtered = []
# # ------CIFAR10-------
# class_counts = {i: 0 for i in range(10)}  # 10 classes for cifar

# -------Imagenet------
from collections import defaultdict
class_counts = defaultdict(int)


with torch.no_grad():
    for images, labels in testloader:
        outputs = wrapped_model(images)
        predicted = outputs.argmax(1)
        for img, label, pred in zip(images, labels, predicted):
            class_id = label.item()
            if pred.item() == class_id and class_counts[class_id] < k:
                images_filtered.append(img)
                labels_filtered.append(label)
                class_counts[class_id] += 1
        if all([count >= 10 for count in class_counts.values()]):
            break

images_filtered = torch.stack(images_filtered)
labels_filtered = torch.tensor(labels_filtered)
print("images_filtered shape:", images_filtered.shape)
print("labels_filtered shape:", labels_filtered.shape)

# Case 2: select 1 correctly classified image -------------------------------------------------
print("\n=== Selecting one images from the filtered images ===") 
N = images_filtered.shape[0]
idx = torch.randint(0, N, (1,)) # Random integer in [0, N-1]
images_filtered = images_filtered[idx]  # This will have shape [1, 3, H, W]
labels_filtered = labels_filtered[idx]
print("imag_single shape:", images_filtered.shape)
print("label_single shape:", labels_filtered.shape)                                                       
print("Original label:", labels_filtered.tolist())




#------------------------------Filter Images(Imagenet)---------------------------
from collections import defaultdict
import torch

# ---------------------------------
# Config
# ---------------------------------
k = 1                     # number of images wanted(1 image per class)
device = torch.device("cpu")

# ---------------------------------
# Containers
# ---------------------------------
images_filtered = []
labels_filtered = []

class_selected = set()     # record which classes are already used

# ---------------------------------
# Filtering loop
# ---------------------------------
wrapped_model.eval()

with torch.no_grad():
    for img, label in testloader:
        img = img.to(device)
        label = label.to(device)

        class_id = label.item()

        # skip if this class already selected
        if class_id in class_selected:
            continue

        # model prediction
        pred = wrapped_model(img).argmax(dim=1).item()

        # keep only correctly classified samples
        if pred == class_id:
            images_filtered.append(img.cpu())
            labels_filtered.append(label.cpu())
            class_selected.add(class_id)

        # stop once we have k different classes
        if len(class_selected) >= k:
            break

# ---------------------------------
# Final check & stack
# ---------------------------------
if len(images_filtered) < k:
    print(
        f"Warning: only collected {len(images_filtered)} "
        f"correctly classified images from distinct classes."
    )

images_filtered = torch.cat(images_filtered, dim=0)
labels_filtered = torch.cat(labels_filtered, dim=0)

print(f"Filtered images shape: {images_filtered.shape}")
print(f"Filtered labels shape: {labels_filtered.shape}")
print(f"Selected classes: {sorted(class_selected)}")



#----------------------------------------Run Attacks------------------------------------------------------------

# ============================================================
# Initialize attacks
# ============================================================
attack_ba = BoundaryAttack(steps=1000)
attack_hsja = HopSkipJumpAttack(steps=1000)

# ============================================================
# Run attacks and get statistics
# ============================================================
ba_stats = run_attack_and_collect_stats(
    attack=attack_ba,
    attack_name="Boundary Attack",
    images=images_filtered,
    labels=labels_filtered,
    wrapped_model=wrapped_model,
    max_queries=max_queries,
    rmse_threshold=rmse_threshold,
    device=device,
)

hsja_stats = run_attack_and_collect_stats(
    attack=attack_hsja,
    attack_name="HSJA",
    images=images_filtered,
    labels=labels_filtered,
    wrapped_model=wrapped_model,
    max_queries=max_queries,
    rmse_threshold=rmse_threshold,
    device=device,
)

# ============================================================
# Final summary (dataset-level)
# ============================================================
print("\n=========== FINAL SUMMARY ===========")
for stats in [ba_stats, hsja_stats]:
    print(f"{stats['attack']}:")
    print(f"  Success rate: {stats['success_rate'] * 100:.2f}%")
    print(f"  Mean L2 (successful): {stats['mean_l2']:.4f}")
    print(f"  Mean queries: {stats['mean_queries']:.1f}")
    print("-----------------------------------")
print("====================================")

# all_stats = {
#     "BA": [],
#     "HSJA": [],
#     # "LW": [],
# }
# success_list = []
# l2_list = []
# query_list = []

# # ---- Boundary Attack statistics ----
# ba_success = []
# ba_l2 = []
# ba_queries = []

# # ---- HSJA statistics ----
# hsja_success = []
# hsja_l2 = []
# hsja_queries = []

# for i in range(images_filtered.shape[0]):
#     img = images_filtered[i:i+1]
#     label = labels_filtered[i:i+1]
#     criterion = Misclassification(label)

#     # ======================
#     # Boundary Attack
#     # ======================
#     qlm_ba = QueryRMSELimitedModel(
#         model=wrapped_model,
#         max_queries=max_queries_ba,
#         original=img,
#         true_label=label,
#         rmse_threshold=rmse_threshold,
#     )
#     fmodel_ba = PyTorchModel(qlm_ba, bounds=(0,1), device=device)

    
#     attack_ba = BoundaryAttack(steps=10000)  
#     adv_ba = None
#     try:
#         adv_ba = attack_ba.run(fmodel_ba, img, criterion)
#     except StopIteration:
#         if qlm_ba.success:
#             adv_ba = qlm_ba.best_adv
#             print("Boundary Attack succeeded (RMSE threshold reached)")
#         else:
#             print("Boundary Attack stopped (budget exhausted)")

#     if adv_ba is not None:
#         ba_stats = evaluate_adversarial(
#             adv=adv_ba,
#             original=img,
#             model=wrapped_model,
#             true_labels=label,
#             device=device,
#             attack_name="BA",
#         )
#         ba_stats["queries"] = qlm_ba.queries
#         all_stats["BA"].append(ba_stats)
#     else:
#         all_stats["BA"].append({
#             "success": False,
#             "queries": qlm_ba.queries,
#         })

#     # ======================
#     # HSJA
#     # ======================
#     qlm_hsja = QueryRMSELimitedModel(
#         model=wrapped_model,
#         max_queries=max_queries_hsja,
#         original=img,
#         true_label=label,
#         rmse_threshold=rmse_threshold,
#     )
#     fmodel_hsja = PyTorchModel(qlm_hsja, bounds=(0,1), device=device)

#     attack_hsja = HopSkipJumpAttack(steps=128) 
#     adv_hsja = None
#     try:
#         adv_hsja = attack_hsja.run(fmodel_hsja,img,criterion)
#     except StopIteration:
#         if qlm_hsja.success:
#             adv_hsja = qlm_hsja.best_adv
#             print("HSJA succeeded (RMSE threshold reached)")
#         else:
#             print("HSJA stopped (budget exhausted)")

#     if adv_hsja is not None:
#         hsja_stats = evaluate_adversarial(
#             adv=adv_hsja,
#             original=img,
#             model=wrapped_model,
#             true_labels=label,
#             device=device,
#             attack_name="HSJA",
#         )
#         hsja_stats["queries"] = qlm_hsja.queries
#         all_stats["HSJA"].append(hsja_stats)
#     else:
#         all_stats["HSJA"].append({
#             "success": False,
#             "queries": qlm_hsja.queries,
#         })

#     # # ======================
#     # # LineWalker (your method)
#     # # ======================

# for atk in ["BA", "HSJA"]:
#     success_rate = sum(s.get("success", False) for s in all_stats[atk]) / len(all_stats[atk])
#     mean_queries = sum(s["queries"] for s in all_stats[atk]) / len(all_stats[atk])
#     print(atk, success_rate, mean_queries)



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









# Result 2: 
# given a fixed query budget, l2 threshold for successfully attacked
# (1) Return the mean number of queries over successfully attacked examples
# (2) return average L2 perturbations over successfully attacked examples
# test1: test on the single image with boundary attack & HSJA attack (untargeted attack)



# # Test the initialization attack directly--------------------------------
# print("\n=== Testing LinearSearchBlendedUniformNoiseAttack ===")
# from foolbox.attacks import LinearSearchBlendedUniformNoiseAttack

# test_init_attack = LinearSearchBlendedUniformNoiseAttack(steps=100)
# test_advs = test_init_attack.run(fmodel, images_filtered, criterion)

# # Check if it's adversarial
# test_preds = wrapped_model(test_advs.to(device)).argmax(1) 
# is_adv = test_preds.ne(labels_filtered.to(device)) 
# print(f"Init attack prediction: {test_preds}")
# print(f"Original label: {labels_filtered.tolist()}")
# print("Is adversarial(per sample): ", is_adv.cpu().tolist())
# print(f"L2 distance: {torch.norm((test_advs.to(device) - images_filtered).flatten()).item():.6f}")


# # Attack 1: Boundary Attack------------------------------------------
# print("\n=== Running Boundary Attack ===")
# # attack_ba = BoundaryAttack(steps=10000)  # Increase steps
# # advs_ba = attack_ba.run(fmodel, images_filtered, criterion) 

# query_limited_model_ba = QueryLimitedModel(wrapped_model, max_queries=max_queries_ba)
# query_limited_model_ba.eval()
# fmodel_ba = PyTorchModel(query_limited_model_ba, bounds=(0, 1), device=device)

# attack_ba = BoundaryAttack(steps=10000)
# advs_ba = None
# try:
#     advs_ba = attack_ba.run(fmodel_ba, images_filtered, criterion)
# except StopIteration:
#     print("Boundary Attack stopped due to query budget")

# if advs_ba is None:
#     print("Boundary Attack did not return an adversarial example")
# else:
#     ba_stats = evaluate_adversarial(
#         adv=advs_ba,
#         original=images_filtered,
#         model=wrapped_model,
#         true_labels=labels_filtered,
#         device=device,
#         attack_name="Boundary Attack",
#     )
#     ba_stats["queries"] = query_limited_model_ba.queries
#     print(ba_stats)
    

# # Attack 2: HSJA Attack------------------------------------------
# print("\n=== Running HSJA Attack ===")
# # attack_hsja = HopSkipJumpAttack(steps=128)
# # advs_hsja = attack_hsja.run(fmodel, images_filtered, criterion)  

# query_limited_model_hsja = QueryLimitedModel(wrapped_model, max_queries=max_queries_hsja)
# query_limited_model_hsja.eval()
# fmodel_hsja = PyTorchModel(query_limited_model_hsja, bounds=(0, 1), device=device)

# attack_hsja = HopSkipJumpAttack(steps=128)
# advs_hsja = None
# try:
#     advs_hsja = attack_hsja.run(fmodel_hsja, images_filtered, criterion)
# except StopIteration:
#     print("HSJA Attack stopped due to query budget")

# if advs_hsja is None:
#     print("HSJA Attack did not return an adversarial example")
# else:
#     hsja_stats = evaluate_adversarial(
#         adv=advs_hsja,
#         original=images_filtered,
#         model=wrapped_model,
#         true_labels=labels_filtered,
#         device=device,
#         attack_name="HSJA Attack",
#     )
#     hsja_stats["queries"] = query_limited_model_hsja.queries
#     print(hsja_stats)


