
import torch
import numpy as np
import math
from robustbench.utils import load_model
from foolbox import PyTorchModel, distance
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack



# Define a helper function
# It returns (1) success rate (2)median queries (3)mean L2 norm

def run_attack(attack, fmodel, images, labels, device="cuda"):
    """
    Runs `attack` against `fmodel` on a batch of images and returns:
      - adv images
      - per-sample success / l2 / queries
      - aggregated metrics (success-rate, median queries, mean l2)

    Works for:
      • Foolbox minimization attacks (HSJ, BoundaryAttack, …)
      • Custom LineWalker that returns (adv, queries) or adv only
    """
    images  = images.to(device)
    labels  = labels.to(device)
    N       = images.size(0)

    # ---------- 1. run the attack -----------------------------------------
    if attack.__class__.__name__.endswith("Attack"):             # Foolbox attack
        raw, clipped, success = attack(fmodel, images, labels, epsilons=None)
        adv_images = clipped
        queries    = torch.full((N,), float("nan"))              # HSJ/BA don't expose per-image query counts
    else:                                                        # LineWalker
        out = attack(fmodel, images, labels)
        if isinstance(out, tuple):
            adv_images, queries = out
            if not isinstance(queries, torch.Tensor):
                queries = torch.tensor(queries, device=device)
        else:
            adv_images = out
            queries    = torch.full((N,), float("nan"))
        success = fmodel(adv_images).argmax(1) != labels

    # ---------- 2. per-sample ℓ2 distance ---------------------------------
    l2_per_img = distance.l2(images, adv_images)     # shape (N,)

    # ---------- 3. aggregated metrics -------------------------------------
    success_mask   = success.bool()
    success_rate   = success_mask.float().mean().item() * 100.0

    # median queries / mean l2 only over successful images
    if success_mask.any():
        median_queries = torch.nanmedian(queries[success_mask]).item()
        mean_l2        = l2_per_img[success_mask].mean().item()
    else:                             # no successes: set to NaN / Inf
        median_queries = float("nan")
        mean_l2        = float("inf")

    # ---------- 4. return dictionary --------------------------------------
    return {
        "adv":            adv_images.detach().cpu(),
        "success":        success.cpu(),
        "l2":             l2_per_img.cpu(),
        "queries":        queries.cpu(),
        # aggregated
        "success_rate":   success_rate,       # %
        "median_queries": median_queries,     # successful imgs only
        "mean_l2":        mean_l2            # successful imgs only
    }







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


#-----------------------Dataset(Imagenet)-------------------------------------------------
# ---------------- 1.  Pre-processing ----------------
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),                      # keeps pixel range in [0,1]
])

root = "./imagenette2-320/val"        # folder with 10 sub-dirs
valset  = ImageFolder(root, transform=transform)
loader  = DataLoader(valset, batch_size=1, shuffle=True, num_workers=4)

# ---------------- 2.  Setup -------------------------
chosen_classes  = list(range(10))     # ImageNette has exactly 10 classes
target_per_cls  = 10                  # 10 images per class → 100 total
collector       = {c: [] for c in chosen_classes}
count           = defaultdict(int)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- 3.  Collect -----------------------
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

