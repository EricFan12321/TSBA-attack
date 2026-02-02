# Purpose of this script: to reproduce the results of Table 1 using the HSJA attack

##------------------------Utilities---------------------------------------
import torch
import torch.nn as nn
import numpy as np
import random

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def collect_correct_imagenet_images(dataset, model, device, num_images):
    model.eval()
    selected = []
    with torch.no_grad():
        for img, label in dataset:
            if len(selected) >= num_images:
                break
            x = img.unsqueeze(0).to(device)
            logits = model(x)
            y_pred = logits.argmax(dim=1).item()
            if y_pred == int(label):
                selected.append((img.cpu(), int(label)))

    if len(selected) < num_images:
        raise RuntimeError(
            f"Only collected {len(selected)} images, expected {num_images}"
        )
    return selected

def evaluate_model_accuracy(
    dataloader,
    wrapped_model: torch.nn.Module,
    device: torch.device,
) -> float:

    wrapped_model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            preds = wrapped_model(images).argmax(dim=1)

            total += labels.size(0)
            correct += (preds == labels).sum().item()

    print('correct images: ', correct)
    print('total images: ', total)
    accuracy = 100.0 * correct / total
    return accuracy

class NormalizedModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1,3,1,1))
        self.register_buffer("std", std.view(1,3,1,1))

    def forward(self, x):
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        x = (x - mean) / std
        return self.model(x)

class QueryCounter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.queries = 0

    def forward(self, x):
        self.queries += x.shape[0]
        return self.model(x)
def compute_rmse(x: torch.Tensor, x_adv: torch.Tensor) -> float:
    """
    x, x_adv: shape (1, C, H, W), values in [0,1]
    """
    assert x.shape == x_adv.shape
    return torch.sqrt(torch.mean((x - x_adv) ** 2)).item()


@torch.no_grad()
def is_adversarial(x_adv: torch.Tensor, x: torch.Tensor, model) -> bool:
    y_orig = model(x).argmax(dim=1).item()
    y_adv = model(x_adv).argmax(dim=1).item()
    return (y_adv != y_orig)

def run_hsja_and_evaluate(
    img,
    label,
    wrapped_model,
    qc_model,
    fb_model,
    attack,
    device,
    query_budget,
):
    """
    Returns:
        rmse_value (float or None)
        queries_used (int)
        success (bool)
    """
    x = img.unsqueeze(0).to(device)
    y = torch.tensor([label], device=device)

    qc_model.queries = 0
    criterion = Misclassification(y)

    advs = attack.run(fb_model, x, criterion)

    queries_used = qc_model.queries
    x_adv = advs[0]
    success = is_adversarial(x_adv, x, wrapped_model)

    if (not success) or queries_used > query_budget:
        return None, queries_used, False

    x_adv = advs[0]
    rmse_value = compute_rmse(x, x_adv)

    return rmse_value, queries_used, True

def evaluate_thresholds(rmse_value, thresholds):
    """
    Returns dict: {threshold: bool}
    """
    return {th: rmse_value <= th for th in thresholds}



from collections import defaultdict

def evaluate_hsja_table1(
    correct_images,
    wrapped_model,
    qc_model,
    fb_model,
    attack,
    device,
    query_budget,
    thresholds,
):
    success_counts = defaultdict(int)
    total_images = len(correct_images)

    for idx, (img, label) in enumerate(correct_images):
        rmse_value, queries, ok = run_hsja_and_evaluate(
            img,
            label,
            wrapped_model,
            qc_model,
            fb_model,
            attack,
            device,
            query_budget,
        )

        if not ok:
            continue  # failed for all thresholds

        threshold_results = evaluate_thresholds(rmse_value, thresholds)
        for th, success in threshold_results.items():
            if success:
                success_counts[th] += 1

        # 🔍 optional debug print
        print(
            f"[{idx:03d}] "
            f"queries={queries:4d}, "
            f"rmse={rmse_value:.5f}"
        )

    success_rates = {
        th: 100.0 * success_counts[th] / total_images
        for th in thresholds
    }

    return success_rates


# ------------------------------------------------------
# Configuration settings for image processing experiments
import torch
set_seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"

QUERY_BUDGET = 1000
RMSE_THRESHOLDS = [0.1, 0.05, 0.01]
NUM_IMAGES = 40

#---------------------------Dataset loading----------------------------
from torchvision.datasets import ImageNet
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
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
num_images = 100
subset = Subset(testset, list(range(num_images)))
testloader = DataLoader(
    subset,               #testset,                                       
    batch_size=1,
    shuffle=True,
    num_workers=2,
)

# Normalization parameters for ImageNet-------------------
mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)


#----------------------------------Model loading ---------------------------------------
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)  
model.eval()

wrapped_model = NormalizedModel(model, mean, std)
wrapped_model.eval()
# ----------------------------Evaluate the accuracy of model -----------------------------
accuracy = evaluate_model_accuracy(testloader, wrapped_model, device)
print(f"Test Accuracy of loaded model: {accuracy:.2f}%")



#----------------------------Filter images-------------------------------------------
correct_images = collect_correct_imagenet_images(
        testset,
        wrapped_model,
        device,
        NUM_IMAGES,
        )

#---------------------------Wrapping model ---------------------------------
import foolbox as fb
qc_model = QueryCounter(wrapped_model)
fb_model = fb.PyTorchModel(qc_model,bounds=(0, 1))

# ---------------------------------------Load HSJA Attack-------------------------
from foolbox.attacks import HopSkipJumpAttack
from foolbox.criteria import Misclassification
attack = HopSkipJumpAttack(
    steps=10,
    initial_gradient_eval_steps=100,
    max_gradient_eval_steps=10000,
    gamma=1.0,
)

#--------------------Test on single image---------------------------------

# img, label = correct_images[0]
# x = img.unsqueeze(0).to(device)                         # image
# y = torch.tensor([label], device=device)                # label

# qc_model.queries = 0

# criterion = Misclassification(y)

# advs = attack.run(fb_model, x,criterion)

# queries_used = qc_model.queries
# success = is_adversarial(advs, x, wrapped_model)  # define a function is_adversarial
# print("queries:", queries_used)
# print("success:", success)


# if queries_used > QUERY_BUDGET:
#     print("Attack failed: query budget exceeded")


# # Get the rmse of the final adversarial example
# rmse = compute_rmse(x, advs)
# print("RMSE of adversarial example:", rmse)

def get_statistic(correct_images,     
                  wrapped_model,
                  qc_model,
                  fb_model,
                  attack,
                  device,):
    img, label = correct_images[0]
    x = img.unsqueeze(0).to(device)                         # image
    y = torch.tensor([label], device=device)                # label
    criterion = Misclassification(y)
                      
    # Get metric 'rsme'
    qc_model.queries = 0
    advs = attack.run(fb_model, x,criterion)
    queries_used = qc_model.queries
    
    # Get metric 'rsme'
    rmse = compute_rmse(x, advs)
    # Get metric 'success'
    success = is_adversarial(advs, x, wrapped_model) 
    return rmse, queries_used, success             # success: wheather the resulting adv is adversarial or not

rmse, queries_used, success = get_statistic(correct_images,     
                                            wrapped_model,
                                            qc_model,
                                            fb_model,
                                            attack,
                                            device)
print("=============Get statistics for single image=================")
print("RMSE of adversarial example:", rmse)
print("queries:", queries_used)
print("success:", success)

#--------------------------single-image sanity check----------------------
# print("=============single-image sanity check=================")
# rmse, queries, ok = run_hsja_and_evaluate(
#     correct_images[0][0],
#     correct_images[0][1],
#     wrapped_model,
#     qc_model,
#     fb_model,
#     attack,
#     device,
#     QUERY_BUDGET,
# )

# print("RMSE:", rmse)
# print("Queries:", queries)
# print("Attack success:", ok)

# #----------------------result of table 1------------------------------
# results = evaluate_hsja_table1(
#     correct_images=correct_images,
#     wrapped_model=wrapped_model,
#     qc_model=qc_model,
#     fb_model=fb_model,
#     attack=attack,
#     device=device,
#     query_budget=QUERY_BUDGET,
#     thresholds=RMSE_THRESHOLDS,
# )

# print("HSJA success rates:")
# for th, rate in results.items():
#     print(f"  RMSE ≤ {th}: {rate:.2f}%")

