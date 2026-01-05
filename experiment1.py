# Purpose of this experiment: to prove our attack(LineWalker) is better(more queries-efficient) than other attacks(boundary attack, HSJA)
import foolbox
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import random



from collections import Counter
from foolbox import PyTorchModel, accuracy, samples
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from foolbox.criteria import Misclassification
from LineWalker import LineWalker



class NormalizedModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.model(x)

print(f"Foolbox version: {foolbox.__version__}")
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
# Test Accuracy of loaded model: 92.59%
model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=True) # Load the public available pretrained resnet20 on cifar10
model = model.to(device)  # <-- Ensure model is on the correct device
model.eval()
# fmodel = PyTorchModel(model, bounds=(0, 1), device=device)  # Wrap with Foolbox



wrapped_model = NormalizedModel(model, mean, std).to(device)
wrapped_model.eval()
fmodel = PyTorchModel(wrapped_model, bounds=(0, 1), device=device)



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

N = images_filtered.shape[0]
idx = torch.randint(0, N, (1,)) # Random integer in [0, N-1]
img_single = images_filtered[idx]  # This will have shape [1, 3, H, W]
label_single = labels_filtered[idx]
print("imag_single shape:", img_single.shape)
print("label_single shape:", label_single.shape)
                                                       
# Already batched and on device from your earlier code, but double-check: 
img_single = img_single.to(device)   # shape [1, 3, 32, 32]
label_single = label_single.to(device)  # shape [1]
print("Original label:", label_single.item())

print("\n=== Testing if ANY adversarial exists ===")

# Test 1: Try a completely random image
random_img = torch.rand_like(img_single).to(device)
pred_random = model(normalize(random_img)).argmax(1).item()
print(f"Random image prediction: {pred_random}")
print(f"Is random image adversarial? {pred_random != label_single.item()}")

# Test 2: Try an image from a different class
different_class = (label_single. item() + 1) % 10  # Next class
different_class_mask = labels_filtered == different_class
if different_class_mask.sum() > 0:
    other_img = images_filtered[different_class_mask][0:1].to(device)
    pred_other = model(normalize(other_img)).argmax(1).item()
    print(f"Different class image prediction: {pred_other}")
    print(f"Is it adversarial? {pred_other != label_single.item()}")
else:
    print("No image from different class found")



#----------------------------------------Run Attacks------------------------------------------------------------
criterion = Misclassification(label_single)


# Test the initialization attack directly
print("\n=== Testing LinearSearchBlendedUniformNoiseAttack ===")
from foolbox.attacks import LinearSearchBlendedUniformNoiseAttack

test_init_attack = LinearSearchBlendedUniformNoiseAttack(steps=100)
test_adv = test_init_attack.run(fmodel, img_single, criterion)

# Check if it's adversarial
test_pred = model(normalize(test_adv.to(device))).argmax(1).item()
print(f"Init attack prediction: {test_pred}")
print(f"Original label: {label_single.item()}")
print(f"Is adversarial?  {test_pred != label_single.item()}")
print(f"L2 distance: {torch.norm((test_adv.to(device) - img_single).flatten()).item():.6f}")


# Attack 1: Boundary Attack
print("\n=== Running Boundary Attack ===")
attack_ba = BoundaryAttack(steps=10000)  # Increase steps
adv_ba = attack_ba.run(fmodel, img_single, criterion)

# Ensure it's a tensor on the right device
if adv_ba is not None:
    adv_ba = adv_ba.to(device)
    pred_ba = model(normalize(adv_ba)).argmax(1).item()
    l2_ba = torch.norm((adv_ba - img_single).flatten()).item()
    print(f"Boundary Attack - Prediction: {pred_ba}, L2: {l2_ba:.6f}")
else:
    print("Boundary Attack returned None!")
    adv_ba = img_single  # Fallback

# Attack 2: HSJA Attack
print("\n=== Running HSJA Attack ===")
attack_hsja = HopSkipJumpAttack(steps=128)
adv_hsja = attack_hsja.run(fmodel, img_single, criterion)

# Check the result
if adv_hsja is not None:
    adv_hsja = adv_hsja.to(device)
    pred_hsja = model(normalize(adv_hsja)).argmax(1).item()
    l2_hsja = torch.norm((adv_hsja - img_single).flatten()).item()
    print(f"HSJA - Prediction: {pred_hsja}, L2: {l2_hsja:.6f}")
    
    # Check if anything changed from initialization
    difference = torch.norm((adv_hsja - img_single).flatten()).item()
    print(f"L2 distance from original: {difference:.6f}")
    
    if difference < 1e-6:
        print("WARNING: Attack returned identical image")
    else:
        print(f"Attack made changes (L2={difference:.4f})")
else:
    print("HSJA returned None!")
    adv_hsja = img_single  # Fallback

# # Attack 1: Boundary Attack
# attack_ba = BoundaryAttack()    # Load attack
# adv_ba = attack_ba.run(fmodel,img_single, criterion) # generate adversarial examples


# # Attack 2: HSJA Attack
# attack_hsja = HopSkipJumpAttack(steps=128)  # Load attack
# adv_hsja = attack_hsja.run(fmodel, img_single, criterion) # generate adversarial examples

# # Check if anything changed
# adv_hsja = adv_hsja.to(device)
# difference = torch.norm((adv_hsja - img_single).flatten()).item()
# print(f"L2 distance from original: {difference:.6f}")

# if difference < 1e-6:
#     print("WARNING: Attack returned identical image (attack likely failed)")
# else:
#     print(f"Attack made changes (L2={difference:.4f})")
#     pred_hsja = model(normalize(adv_hsja)).argmax(1).item()
#     print(f"Adversarial prediction: {pred_hsja}")
#     print(f"Attack succeeded: {pred_hsja != label_single. item()}")

# # Attack 3: LineWalker Attack
# attack_lw = LineWalker()
# adv_lw = attack_lw(fmodel, images, labels.to(device))


# Tests------------------------------------------------------------------------------------------------
# # Test 1: 
# # Test whether Boundary Attack & HSJA work: generate adversarial examples using these two attacks
# print("True label:", label_single.item() )
# print("Original prediction:", model(normalize(img_single)).argmax(1).item())
# print("Adversarial prediction of Boundary Attack:", model(normalize(adv_ba.to(device))).argmax(1).item())
# print("Adversarial prediction of HSJA:", model(normalize(adv_hsja.to(device))).argmax(1).item())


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








