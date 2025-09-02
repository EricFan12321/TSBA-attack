
import torch
import numpy as np
import math
from robustbench.utils import load_model
from foolbox import PyTorchModel
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack
from utilites import run_attack 

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from collections import defaultdict
from LineWalker import LineWalker



#-----------------------Dataset(Imagenet)-------------------------------------------------
# ---------------- 1.  Pre-processing ----------------
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),                      # keeps pixel range in [0,1]
])

root = "/imagenet"        # folder with 10 sub-dirs
valset  = ImageFolder(root, transform=transform)
loader  = DataLoader(valset, batch_size=1, shuffle=True, num_workers=4)


#--------------------Models---------------------------------------------------------------
# Standard model
model_std    = load_model('Standard_R50', dataset='imagenet', threat_model='Linf')
# Defense1:  (PGD / TRADES robust)
model_pgd    = load_model('Engstrom2019Robustness', dataset='imagenet', threat_model='Linf')
# Defense2: (Randomized Smoothing robust)
model_rs = load_model('Salman2020Do_R50', dataset='imagenet', threat_model='Linf')

# Wrap with Foolbox
fmodel_std = PyTorchModel(model_std, bounds=(0, 1))
fmodel_adv = PyTorchModel(model_pgd, bounds=(0, 1))
fmodel_rs = PyTorchModel(model_rs, bounds=(0, 1))
#--------------------Verify the accuracy of models---------------------------------------------------------------

#-----------------------Dataset(Imagenet)-------------------------------------------------
# ---------------- 1.  Pre-processing ----------------
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),                      # keeps pixel range in [0,1]
])

root = "/imagenet"        # folder with 10 sub-dirs
valset  = ImageFolder(root, transform=transform)
loader  = DataLoader(valset, batch_size=1, shuffle=True, num_workers=4)

# ---------------- 2.  Setup -------------------------
# Pick 10 random classes from ImageNet for the experiment (or specify which ones you want)
all_classes = list({label for _, label in valset.samples})
import random
chosen_classes = random.sample(all_classes, 10)
print(f"Chosen classes: {chosen_classes}")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- 3.  Collect -----------------------
target_per_cls  = 10                  # 10 images per class → 100 total
collector       = {c: [] for c in chosen_classes}
count           = defaultdict(int)
with torch.no_grad():
    for img, lbl in loader:
        cls = lbl.item()
        # skip if not in our class list or already full
        if cls not in chosen_classes or count[cls] >= target_per_cls:
            continue
        img = img.to(DEVICE)
        # batch dim = 1, squeeze → (3,224,224) for storage
        img_no_batch = img.squeeze(0)
        # ---------- check prediction correctness ----------
        if (model_std(img).argmax(1).item() == cls and
            model_pgd(img).argmax(1).item() == cls and
            model_rs(img).argmax(1).item()  == cls):
            collector[cls].append(img_no_batch.cpu())
            count[cls] += 1
            # exit early when all classes reach target
            if all(cnt >= target_per_cls for cnt in count.values()):
                break

# ---------------- 4.  Verify & stack ----------------
print("Images collected per class:", dict(count))
# ensure we really have 10 × 10
assert all(count[c] == target_per_cls for c in chosen_classes), \
       "Some class does not have 10 images!"

images = torch.cat([torch.stack(collector[c]) for c in chosen_classes], dim=0)
labels = torch.tensor([c for c in chosen_classes for _ in range(target_per_cls)])
print("Dataset ready:", images.shape)     # (100, 3, 224, 224)




#-------------------------Attacks-------------------------------------------------
# Load attacks
hsj = HopSkipJumpAttack()
ba = BoundaryAttack()
lw = LineWalker()

#-------------------------Results-------------------------------------------------
results = {}

for name, fmodel in {
    "Standard": fmodel_std,
    "Adversarial": fmodel_adv,
    "SmoothAdv": fmodel_rs
}.items():
    results[name] = {}
    results[name]['HSJ'] = run_attack(hsj, fmodel, images, labels)
    results[name]['BA']  = run_attack(ba, fmodel, images, labels)
    results[name]['LW']  = run_attack(lw, fmodel, images, labels)

