import torch
from foolbox import distance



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
