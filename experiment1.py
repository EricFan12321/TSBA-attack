# Purpose of this experiment: to prove our attack(LineWalker) is better than other attacks(boundary attack, HSJA)
# Changes to be made: 
# (1) image normalization
# (2) the predition is wrong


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

# Normalization parameters for CIFAR-10-----------------------------------------
mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).reshape(1, 3, 1, 1)
std = torch.tensor([0.2023, 0.1994, 0.2010], device=device).reshape(1, 3, 1, 1)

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
# model.eval()

# # Wrap with Foolbox
# fmodel = PyTorchModel(model, bounds=(0, 1))

# Evaluate accuracy----------------------------------------------------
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
# Select 10 correctly classified per class
# Parameters
num_classes = 10
samples_per_class = 10
selected_images = []
selected_labels = []
class_counts = {i: 0 for i in range(num_classes)}

with torch.no_grad():
    for imgs, labels in testloader:
        if all(count >= samples_per_class for count in class_counts.values()):
            break
        imgs = imgs.to(device)
        labels = labels.to(device)
        predictions = model(normalize(imgs)).argmax(1)  # Model expects normalized input
        for img, label, pred in zip(imgs, labels, predictions):
            if pred == label:
                class_idx = label.item()
                if class_counts[class_idx] < samples_per_class:
                    selected_images.append(img.cpu())  # no need for img[0], already individual
                    selected_labels.append(class_idx)
                    class_counts[class_idx] += 1

images = torch.stack(selected_images)   # images are on cpu
labels = torch.tensor(selected_labels)

# Shuffle to avoid class ordering
indices = list(range(len(labels)))
random.shuffle(indices)
images = images[indices]
labels = labels[indices]

# ✅ Verification
print(f"Total selected images: {images.shape[0]}")  # Should print 100
class_distribution = Counter(labels.tolist())  # sort labels
for cls in sorted(class_distribution):
    print(f"Class {cls}: {class_distribution[cls]} samples") # count number of images each class



# # ImageNet-------------------------------------------------------------------

# # Preprocessing for ImageNet (standard for pretrained ResNet-50)
# transform = transforms.Compose([
#     transforms.Resize(256),               # Resize to 256 on smaller edge
#     transforms.CenterCrop(224),           # Crop to 224x224
#     transforms.ToTensor(),                # Convert to tensor
#     transforms.Normalize(                 # Normalize with ImageNet stats
#         mean=[0.485, 0.456, 0.406],
#         std=[0.229, 0.224, 0.225]
#     )
# ])

# # Path to manually downloaded ImageNet validation set
# imagenet_val_path = '/path/to/imagenet/val'  # Replace with actual path

# # Load ImageNet validation set
# imagenet_val = torchvision.datasets.ImageNet(
#     root=imagenet_val_path,
#     split='val',
#     transform=transform
# )

# # Create DataLoader
# val_loader = torch.utils.data.DataLoader(imagenet_val, batch_size=1, shuffle=True)


# # For ImageNet, we select 100 correctly classified test images, evenly distributed among 10 randomly chosen classes.
# # ----- Randomly Choose 10 Classes -----
# all_classes = list(set([target for _, target in imagenet_val]))
# selected_classes = random.sample(all_classes, 10)

# # ----- Collect 10 Correct Predictions per Class -----
# correct_by_class = defaultdict(list)

# with torch.no_grad():
#     for idx, (x, y) in enumerate(val_loader):
#         x, y = x.to(device), y.to(device)
#         pred = model(x).argmax(1)
#         if pred.item() == y.item() and y.item() in selected_classes:
#             correct_by_class[y.item()].append(idx)

#         # Stop early if we have 10 correct from each class
#         if all(len(correct_by_class[c]) >= 10 for c in selected_classes):
#             break

# # ----- Flatten 100 Sample Indices -----
# selected_indices = []
# for c in selected_classes:
#     selected_indices.extend(correct_by_class[c][:10])  # 10 per class

# # ----- Create Subset Loader -----
# subset_dataset = Subset(imagenet_val, selected_indices)
# subset_loader = DataLoader(subset_dataset, batch_size=1, shuffle=False)

# print(f"Selected {len(selected_indices)} images from {len(selected_classes)} classes.")



#----------------------------------------Run Attacks------------------------------------------------------------

# Choose one image
img_single = images[0:1].to(device)  # shape [1, 3, 32, 32], unnormalized
label_single = labels[0:1].to(device)

# Run HSJ on one image
epsilons = [0.05, 0.1, 0.2, 0.3, 0.4]  # Try a range, or a single higher value
attack_hsj = HopSkipJumpAttack(steps=128, max_queries=20000)  # Increased steps/queries

adversarial = attack_hsj(fmodel, img_batch, label_batch, epsilons=epsilons)
adv = attack_hsj(fmodel, img_single, label_single, epsilons=None)


print(type(adv))

# If adv is a tuple: (adversarial_images, success_flags) or similar
if isinstance(adv, tuple):
    adv_images = adv[0]
else:
    adv_images = adv

pred_orig = model(normalize(img_single)).argmax(1)
pred_adv = model(normalize(adv_images)).argmax(1)


# Print the original label and 
print("The true label of the chosen image is: ", label_single.item())
print("The predicted label of the orginal image is: ", pred_orig)
print("The predicted label of the adversarial image is: ", pred_adv)

# # Run Boundary Attack
# attack_ba = BoundaryAttack()
# adv_ba = attack_ba(fmodel, images, labels.to(device), epsilons=None)

# # Run LineWalker Attack
# attack_lw = LineWalker()
# adv_lw = attack_lw(fmodel, images, labels.to(device))


# Illustration------------------------------------------------------------------------------------------------
# Pick the index you want to visualize
index = 0

# #Convert tensors to numpy arrays for matplotlib (assume single image)
# orig_img = img_batch[0].detach().cpu().numpy()  # [3,32,32]
# adv_img = adversarial[0].detach().cpu().numpy() # [3,32,32]

# # For matplotlib: [C,H,W] -> [H,W,C], and clip to valid range [0,1]
# adv_img = adv_img[0]
# print("adv_img shape:", adv_img.shape)
# orig_img = np.transpose(orig_img, (1, 2, 0))
# adv_img = np.transpose(adv_img, (1, 2, 0))
# orig_img = np.clip(orig_img, 0, 1)
# adv_img = np.clip(adv_img, 0, 1)

# # 1. Get the original and adversarial image tensors
# orig_img_tensor = img_batch[0].detach().cpu()                 # [3,32,32]
# adv_img_tensor = adversarial[0].detach().cpu()                # [3,32,32]

# # 2. Convert to numpy for plotting
# orig_img_np = np.transpose(orig_img_tensor.numpy(), (1, 2, 0))
# adv_img_np = np.transpose(adv_img_tensor.numpy()[0], (1, 2, 0))
# orig_img_np = np.clip(orig_img_np, 0, 1)
# adv_img_np = np.clip(adv_img_np, 0, 1)


# print("orig_img_tensor shape:", orig_img_tensor.shape) #add unsquezee(0) only when its shape is [3,32,32]
# print("adv_img_tensor shape:", adv_img_tensor.shape) #add unsquezee(0) only when its shape is [3,32,32]


# # Predict labels using the model
# model.eval()
# with torch.no_grad():
#     orig_pred = model(orig_img_tensor.unsqueeze(0).to(device)).argmax(1).item()
#     adv_pred = model(adv_img_tensor.to(device)).argmax(1).item()

# # CIFAR-10 class names
# cifar10_classes = [
#     'airplane', 'automobile', 'bird', 'cat', 'deer',
#     'dog', 'frog', 'horse', 'ship', 'truck'
# ]




# # Plot side by side
# plt.figure(figsize=(7,3))
# plt.subplot(1,2,1)
# plt.imshow(orig_img_np)
# plt.title(f"Original\nPred: {cifar10_classes[orig_pred]} ({orig_pred})")
# plt.axis("off")

# plt.subplot(1,2,2)
# plt.imshow(adv_img_np)
# plt.title(f"Adversarial\nPred: {cifar10_classes[adv_pred]} ({adv_pred})")
# plt.axis("off")

# plt.tight_layout()
# plt.savefig("comparison.png")
# plt.show()

# # Optionally, save as individual files
# plt.imsave("original.png", orig_img)
# plt.imsave("adversarial.png", adv_img)



# #------------------------------------------Results------------------------------------------------------------
# # Example structure of your results: each is a list (one per run/image) of arrays (l2 norm at each query)
# # Replace these toy values with your actual collected data (l2 norms at different query budgets)
# boundary_attack_l2s = [
#     np.random.uniform(8, 2, 10000),  # shape: (num_queries,)
#     np.random.uniform(8, 2, 10000),
#     np.random.uniform(8, 2, 10000)
# ]
# hsj_attack_l2s = [
#     np.random.uniform(7, 2.2, 10000),
#     np.random.uniform(7, 2.2, 10000),
#     np.random.uniform(7, 2.2, 10000)
# ]
# my_attack_l2s = [
#     np.random.uniform(6.5, 2, 10000),
#     np.random.uniform(6.5, 2, 10000),
#     np.random.uniform(6.5, 2, 10000)
# ]

# # Stack and compute mean/std along axis 0 (across runs/images)
# boundary_l2 = np.stack(boundary_attack_l2s)
# hsj_l2 = np.stack(hsj_attack_l2s)
# my_l2 = np.stack(my_attack_l2s)

# num_queries = np.arange(boundary_l2.shape[1])

# def plot_with_shade(ax, x, y, std, color, label):
#     ax.plot(x, y, color=color, label=label)
#     ax.fill_between(x, y - std, y + std, color=color, alpha=0.3)

# fig, ax = plt.subplots(figsize=(8, 6))

# plot_with_shade(
#     ax, num_queries, boundary_l2.mean(axis=0), boundary_l2.std(axis=0), color='red', label='Boundary attack'
# )
# plot_with_shade(
#     ax, num_queries, hsj_l2.mean(axis=0), hsj_l2.std(axis=0), color='orange', label='HopSkipJump attack'
# )
# plot_with_shade(
#     ax, num_queries, my_l2.mean(axis=0), my_l2.std(axis=0), color='blue', label='My attack'
# )

# ax.set_yscale('log')
# ax.set_xlabel('Number of Queries', fontsize=14)
# ax.set_ylabel(r'$\ell_2$ Distance', fontsize=14)
# ax.set_title(r'Untargeted $\ell_2$ (MNIST, CNN)', fontsize=16)
# ax.legend(fontsize=12)
# ax.set_xlim(0, 10000)
# ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000])
# ax.set_xticklabels(['0K', '2K', '4K', '6K', '8K', '10K'])
# plt.tight_layout()
# plt.show()



