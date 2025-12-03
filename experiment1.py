# Purpose of this experiment: to prove our attack(LineWalker) is better(more queries-efficient) than other attacks(boundary attack, HSJA)

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import random

from collections import Counter
from foolbox import PyTorchModel, accuracy, samples
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from LineWalker import LineWalker

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "CPU")

#----------------------------------------Dataset------------------------------------------------------------------
# CIFAR10-------------------------------------------------------------------
batch_size = 256
transform = transforms.ToTensor() # <-- Only unnormalized
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=4
)



# ImageNet-------------------------------------------------------------------
# batch_size = 256
# transform = transforms.Compose([
#     transforms.Resize(256),               # Resize to 256 on smaller edge
#     transforms.CenterCrop(224),           # Crop to 224x224
#     transforms.ToTensor()
# ])
# imagenet_val_path = '/path/to/imagenet/val'  
# testset = torchvision.datasets.ImageNet(
#     root=imagenet_val_path,
#     split='val',
#     transform=transform
# )
# testloader = torch.utils.data.DataLoader(
#     testset,
#     batch_size=batch_size,
#     shuffle=False,
#     num_workers=4
# )


# Normalization parameters for CIFAR-10-----------------------------------------
mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).reshape(1, 3, 1, 1)
std = torch.tensor([0.2023, 0.1994, 0.2010], device=device).reshape(1, 3, 1, 1)

# # Normalization parameters for ImageNet-----------------------------------------
# mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
# std = torch.tensor(std=[0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)

def normalize(imgs):
    # imgs: [N, 3, 32, 32] or [3, 32, 32], device must match model
    return (imgs - mean) / std


#----------------------------------------Model---------------------------------------------------------------------
# Resnet20 for CIFAR-10----------------------------------------------------
model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=True) # Load the public available pretrained resnet20 on cifar10
model = model.to(device)  # <-- Ensure model is on the correct device
model.eval()
fmodel = PyTorchModel(model, bounds=(0, 1))  # Wrap with Foolbox

# # Resnet50 for ImageNet--------------------------------------------------
# from torchvision.models import resnet50
# model = resnet50(pretrained=True)
# model = model.to(device)  # <-- Ensure model is on the correct device
# model.eval()
# fmodel = PyTorchModel(model, bounds=(0, 1))  # # Wrap with Foolbox


# Evaluate accuracy of model----------------------------------------------------
correct = 0
total = 0
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        predicted = model(normalize(images)).argmax(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of loaded model: {accuracy:.2f}%")

#--------------------------------------------Filter Images-------------------------------------------------------------
# Q1: What images should be used for generating adversarial examples?
# A1: The correctly classified images would be used for generating adversarial examples.
# Q2: How many images in CIFAR-10 and ImageNet should be used for generating adversarial examples?
# A2: 10 images per class for CIFAR10 and Imagenet




# Case 1: select 10 correctly classified images/each class-------------------------------------
k =10    # number of images/class
images_filtered = []
labels_filtered = []
class_counts = {i: 0 for i in range(10)}  # 10 classes for cifar

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(normalize(images))
        predicted = outputs.argmax(1)
        for img, label, pred in zip(images, labels, predicted):
            class_id = label.item()
            if pred.item() == class_id and class_counts[class_id] < k:
                images_filtered.append(img.cpu())
                labels_filtered.append(label.cpu())
                class_counts[class_id] += 1
        if all([count >= 10 for count in class_counts.values()]):
            break

images_filtered = torch.stack(images_filtered)
labels_filtered = torch.tensor(labels_filtered)
print("images_filtered shape:", images_filtered.shape)
print("labels_filtered shape:", labels_filtered.shape)

# Case 2: select 1 correctly classified image -------------------------------------------------
import random

# Determine number of classes based on dataset (fallback to 1000 for ImageNet-like datasets)
if hasattr(testset, 'classes'):
    num_classes = len(testset.classes)
else:
    num_classes = 1000

# First pass: collect up to one correctly-classified example per class (fast single scan)
class_examples = {}  # class_id -> (img_cpu, label_cpu)

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(normalize(images))
        predicted = outputs.argmax(1)
        for img, label, pred in zip(images, labels, predicted):
            cid = label.item()
            if pred.item() == cid and cid not in class_examples:
                class_examples[cid] = (img.cpu(), label.cpu())
        # stop early if we found examples for all classes
        if len(class_examples) >= num_classes:
            break

# If we have at least one correctly classified class, pick a random class from those found
if len(class_examples) > 0:
    selected_class = random.choice(list(class_examples.keys()))
    selected_image_cpu, selected_label_cpu = class_examples[selected_class]
else:
    # Fallback: scan until we find any correctly classified image
    selected_image_cpu = None
    selected_label_cpu = None
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(normalize(images))
            predicted = outputs.argmax(1)
            for img, label, pred in zip(images, labels, predicted):
                if pred.item() == label.item():
                    selected_image_cpu = img.cpu()
                    selected_label_cpu = label.cpu()
                    break
            if selected_image_cpu is not None:
                break
    if selected_image_cpu is None:
        raise RuntimeError("Failed to find any correctly classified image in the dataset.")
    selected_class = selected_label_cpu.item()

# Prepare tensors for attacks (on device, batched)
img_single = selected_image_cpu.unsqueeze(0).to(device)         # [1, 3, H, W]
label_single = torch.tensor([selected_label_cpu.item()], device=device)  # [1]

                                                       

#----------------------------------------Run Attacks------------------------------------------------------------
# # Attack 1: Boundary Attack
# attack_ba = BoundaryAttack()    # Load attack
# adv_ba = attack_ba(fmodel, images, labels.to(device), epsilons=None) # generate adversarial examples


# Attack 2: HSJA Attack
attack_hsja = HopSkipJumpAttack(steps=128)  # Load attack
adv_hsja = attack_hsja(fmodel, img_single, label_single, epsilons=0.2) # generate adversarial examples

# # Attack 3: LineWalker Attack
# attack_lw = LineWalker()
# adv_lw = attack_lw(fmodel, images, labels.to(device))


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

