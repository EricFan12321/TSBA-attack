import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
import numpy as np
import random
import csv
import foolbox as fb
from LineWalker import LineWalker  # Make sure your LineWalker class is saved in linewalker.py


# ----- Set seeds for reproducibility -----
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

def normalize(imgs):
    mean = torch.tensor([0.5, 0.5, 0.5], device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], device=imgs.device).view(1, 3, 1, 1)
    return (imgs - mean) / std


# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained ResNet18 on CIFAR-10 (use chenyaofo's GitHub pretrained weights)
model = torch.hub.load('chenyaofo/pytorch-cifar-models', 'cifar10_resnet20', pretrained=True)
model = model.to(device)
model.eval()

# Wrap model in Foolbox
fmodel = fb.PyTorchModel(model, bounds=(0, 1))

# Prepare CIFAR-10 test images
transform = transforms.Compose([
    transforms.ToTensor()
])

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)

# Select correctly classified examples (1 per class)
selected_images = []
selected_labels = []
class_count = [0] * 10

for images, labels in testloader:
    images = images.to(device)
    labels = labels.to(device)

    preds = model(images).argmax(dim=1)
    for img, label, pred in zip(images, labels, preds):
        if pred == label and class_count[label] == 0:
            selected_images.append(img)
            selected_labels.append(label)
            class_count[label] += 1
        if sum(class_count) == 10:
            break
    if sum(class_count) == 10:
        break

images = torch.stack(selected_images)
labels = torch.tensor(selected_labels).to(device)

print("Selected images from 10 classes.")

# Run LineWalker attack
attack = LineWalker(max_queries=5000, sigma1=0.1, device=device)
normalized_images = normalize(images)
adv_images = attack(fmodel, normalized_images, labels)


# Evaluate success
original_preds = model(normalize(images)).argmax(dim=1)
adv_preds = model(normalize(adv_images)).argmax(dim=1)

for i in range(len(images)):
    print(f"Sample {i}: True Label = {labels[i].item()}, Original Pred = {original_preds[i].item()}, Adv Pred = {adv_preds[i].item()}")

success = (adv_preds != labels).sum().item()
print(f"\nAttack Success Rate: {success}/10")
