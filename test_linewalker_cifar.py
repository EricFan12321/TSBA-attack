import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
import numpy as np
import random
import eagerpy as ep
import csv
import foolbox as fb
from LineWalker import LineWalker  # Make sure your LineWalker class is saved in linewalker.py


# ----- Set seeds for reproducibility -----
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

def normalize(imgs):
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010], device=imgs.device).view(1, 3, 1, 1)
    return (imgs - mean) / std

def denormalize(imgs):
    mean = torch.tensor([0.5, 0.5, 0.5], device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], device=imgs.device).view(1, 3, 1, 1)
    return imgs * std + mean

def save_comparison(orig_img, adv_img, orig_label, adv_label, sample_idx, run_idx, save_dir="adv_examples"):
    os.makedirs(save_dir, exist_ok=True)
    # Denormalize
    orig_img = denormalize(orig_img).squeeze(0).detach().cpu().numpy().transpose(1,2,0)
    adv_img = denormalize(adv_img).squeeze(0).detach().cpu().numpy().transpose(1,2,0)
    orig_img = np.clip(orig_img, 0, 1)
    adv_img = np.clip(adv_img, 0, 1)
    # Plot and save
    fig, axs = plt.subplots(1, 2, figsize=(6,3))
    axs[0].imshow(orig_img)
    axs[0].set_title(f"Original (class {orig_label})")
    axs[0].axis('off')
    axs[1].imshow(adv_img)
    axs[1].set_title(f"Adversarial (class {adv_label})")
    axs[1].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"sample_{sample_idx}_run_{run_idx}_orig_vs_adv.png"))
    plt.close(fig)

# ------------------------------------Configuration -------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_runs = 5  # Number of attack runs per image
max_queries = 5000

#--------------------------------------Model-----------------------------------------------------
# Load pretrained ResNet20 on CIFAR-10 (use chenyaofo's GitHub pretrained weights)
model = torch.hub.load('chenyaofo/pytorch-cifar-models', 'cifar10_resnet20', pretrained=True)
model = model.to(device)
model.eval()
# # Wrap model in Foolbox
# fmodel = fb.PyTorchModel(model, bounds=(0, 1), preprocessing=dict(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))

#--------------------------------------Dataset--------------------------------------------------
# Prepare CIFAR-10 test images
transform = transforms.Compose([
    transforms.ToTensor()
])
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)

#-------------------------------------Verify the accuracy of model--------------------------------
correct = 0
total = 0
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        preds = model(normalize(images)).argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of loaded model: {accuracy:.2f}%")

#-------------------------------------Select images-----------------------------------------------
# Select correctly classified examples (1 per class)
selected_images = []
selected_labels = []
class_count = [0] * 10

for images, labels in testloader:
    images = images.to(device)
    labels = labels.to(device)
    preds = model(normalize(images)).argmax(dim=1)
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

# Run attack multiple times per image
overall_success = 0 

for i in range(len(images)):
    img = images[i].unsqueeze(0)
    label = labels[i].unsqueeze(0)
    img_success = 0
    query_list = []

    for run in range(num_runs):
        attack = LineWalker(max_queries=max_queries, sigma1=0.2, sigma2=0.1, num_neighbors=100, device=device)
        x_adv, used_queries = attack.run(model, img, label)
        pred_adv = model(normalize(x_adv)).argmax(dim=1)

        success = pred_adv.item() != label.item()
        img_success += int(success)
        query_list.append(used_queries)

        print(f"Run {run + 1} - Sample {i}: True = {label.item()}, Adv = {pred_adv.item()}, Queries = {used_queries}, Success = {success}")
        if run == 0:
            save_comparison(img, x_adv, label.item(), pred_adv.item(), i, run)

    print(f">>> Sample {i} — Success Rate = {img_success}/{num_runs}, Avg Queries = {np.mean(query_list):.1f}\n")
    overall_success += img_success

print(f"\nOverall Attack Success Rate: {overall_success}/{len(images) * num_runs}")



