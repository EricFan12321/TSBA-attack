# Q1: What is this experiment for?
# To test the attacks against 3 different robust models, and compare their performance
# Q2: What datasets do we use?
# Imagenet images
#---Option 1: 3 subdatasets that each model correctly classifies
#---Option 2: images that all 3 models correctly classify

# Q3: What models do we use, and why?
# we use 3 different models from the robustbench library: 'Standard_R50', 'Engstrom2019Robustness',  'Salman2020Do_R50'

#Q4: what would the result look like?


import torch
import numpy as np
import math
from robustbench.utils import load_model
from foolbox import PyTorchModel
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from utilites import run_attack 
import torchvision.models as models

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from collections import defaultdict
from LineWalker import LineWalker




# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "CPU")

# ----------------------Normalization parameters for ImageNet---------------------------------
mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)

def normalize(imgs):
    # imgs: [N, 3, H, W] or [3, H, W], device must match model
    return (imgs - mean) / std


#-----------------------Dataset(Imagenet)-------------------------------------------------
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),                      # keeps pixel range in [0,1]
])

root = "data/ILSVRC2012_img_val"        # folder with 10 sub-dirs
valset  = ImageFolder(root, transform=transform)
loader  = DataLoader(valset, batch_size=1, shuffle=True, num_workers=4)
print(loader.dataset.class_to_idx)

#--------------------Models---------------------------------------------------------------
# Standard model
model_std    = load_model('Standard_R50', dataset='imagenet', threat_model='Linf')
# Defense1:  (PGD / TRADES robust)
model_pgd    = load_model('Engstrom2019Robustness', dataset='imagenet', threat_model='Linf')
# Defense2: (Randomized Smoothing robust)
model_rs = load_model('Salman2020Do_R50', dataset='imagenet', threat_model='Linf')

#pretrained resnet50
model_rs50 = models.resnet50(pretrained=True).eval().to(device)

# Wrap with Foolbox
fmodel_std = PyTorchModel(model_std, bounds=(0, 1))
fmodel_adv = PyTorchModel(model_pgd, bounds=(0, 1))
fmodel_rs = PyTorchModel(model_rs, bounds=(0, 1))


# #--------------------check for label mismatch-------------------------------------------
# with torch.no_grad():
#     for i, (images, labels) in enumerate(loader):
#         images, labels = images.to(device), labels.to(device)
#         norm_images = normalize(images)
#         pred_rs50 = model_rs50(norm_images).argmax(1)
#         pred_std = model_std(norm_images).argmax(1)
#         pred_pgd = model_pgd(norm_images).argmax(1)
#         pred_rs = model_rs(norm_images).argmax(1)

#         print(f"Batch {i}:")
#         print(f"True labels: {labels.cpu().numpy()}")
#         print(f"pretrained resnet50 model predictions: {pred_rs50.cpu().numpy()}")
#         print(f"Standard model predictions: {pred_std.cpu().numpy()}")
#         print(f"PGD model predictions: {pred_pgd.cpu().numpy()}")
#         print(f"RS model predictions: {pred_rs.cpu().numpy()}")

#         if i > 5:
#             break


# #--------------------Verify the accuracy of models---------------------------------------------------------------
correct = 0
total = 0
with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predicted = model_rs50(normalize(images)).argmax(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of pretrained model: {accuracy:.2f}%")




correct = 0
total = 0
with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predicted = model_std(normalize(images)).argmax(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of standard model: {accuracy:.2f}%")

correct = 0
total = 0
with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predicted = model_pgd(normalize(images)).argmax(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of pgd model: {accuracy:.2f}%")


correct = 0
total = 0
with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predicted = model_rs(normalize(images)).argmax(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of rs model: {accuracy:.2f}%")



# # -------------------------- Select images -------------------------------------------
# # Select 10 correctly classified per class
# # Parameters
# num_classes = 10
# samples_per_class = 10
# selected_images = []
# selected_labels = []
# class_counts = {i: 0 for i in range(num_classes)}

# with torch.no_grad():
#     for imgs, labels in loader:
#         if all(count >= samples_per_class for count in class_counts.values()):
#             break
#         imgs = imgs.to(device)
#         labels = labels.to(device)
#         predictions = model_std(normalize(imgs)).argmax(1)  # Model expects normalized input
#         for img, label, pred in zip(imgs, labels, predictions):
#             if pred == label:
#                 class_idx = label.item()
#                 if class_counts[class_idx] < samples_per_class:
#                     selected_images.append(img.cpu())  # no need for img[0], already individual
#                     selected_labels.append(class_idx)
#                     class_counts[class_idx] += 1

# selected_images = torch.stack(selected_images)   # images are on cpu
# selected_labels = torch.tensor(selected_labels)




# # ---------------- 4.  Verify & stack ----------------
# print("Images collected per class:", dict(count))
# # ensure we really have 10 × 10
# assert all(count[c] == target_per_cls for c in chosen_classes), \
#        "Some class does not have 10 images!"

# images = torch.cat([torch.stack(collector[c]) for c in chosen_classes], dim=0)
# labels = torch.tensor([c for c in chosen_classes for _ in range(target_per_cls)])
# print("Dataset ready:", images.shape)     # (100, 3, 224, 224)




# #-------------------------Attacks-------------------------------------------------
# # Load attacks
# hsj = HopSkipJumpAttack()
# ba = BoundaryAttack()
# lw = LineWalker()

# #-------------------------Results-------------------------------------------------
# results = {}

# for name, fmodel in {
#     "Standard": fmodel_std,
#     "Adversarial": fmodel_adv,
#     "SmoothAdv": fmodel_rs
# }.items():
#     results[name] = {}
#     results[name]['HSJ'] = run_attack(hsj, fmodel, images, labels)
#     results[name]['BA']  = run_attack(ba, fmodel, images, labels)
#     results[name]['LW']  = run_attack(lw, fmodel, images, labels)

