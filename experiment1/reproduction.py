# Purpose of this script: to reproduce the results of Table 1 using the HSJA attack

##------------------------Utilities---------------------------------------
import torch
import numpy as np
import random

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def collect_correct_imagenet_images(dataset, model, device, num_images):
    selected = []
    for img, label in dataset:
        if len(selected) >= num_images:
            break
        x = img.unsqueeze(0).to(device)
        logits = model(x)
        y_pred = logits.argmax(dim=1).item()
        if y_pred == label:
            selected.append((img, label))

    assert len(selected) == num_images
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


# ------------------------------------------------------
# Configuration settings for image processing experiments
import torch
set_seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"

QUERY_BUDGET = 1000
RMSE_THRESHOLDS = [0.1, 0.05, 0.01]
NUM_IMAGES = 200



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
testloader = DataLoader(
    testset,               #testset,                                       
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
    steps=64,
    initial_num_evals=100,
    max_num_evals=10000,
    gamma=1.0,
)

#--------------------Test on single image---------------------------------
img, label = correct_images[0]
x = img.unsqueeze(0).to(device)                         # image
y = torch.tensor([label], device=device)                # label

qc_model.queries = 0

criterion = Misclassification(y)

advs, _, success = attack(
    fb_model,
    x,
    criterion,
    epsilons=None,
)

queries_used = qc_model.queries
print("queries:", queries_used)
print("success:", success.item())


if queries_used > QUERY_BUDGET:
    print("Attack failed: query budget exceeded")
