import torch
import torch.nn as nn
import numpy as np
from foolbox import PyTorchModel
from foolbox.criteria import Misclassification


class QueryRMSELimitedModel(torch.nn.Module):
    def __init__(self, model, max_queries, original, true_label, rmse_threshold):
        super().__init__()
        self.model = model
        self.max_queries = max_queries
        self.original = original.detach()
        self.true_label = true_label.detach()
        self.rmse_threshold = rmse_threshold

        self.queries = 0
        self.best_adv = None
        self.success = False
        self.best_rmse = float("inf")

    def forward(self, x):
        self.queries += 1

        if self.queries > self.max_queries:
            raise StopIteration(
                f"Query budget exceeded: {self.queries} > {self.max_queries}"
            )

        logits = self.model(x)
        preds = logits.argmax(dim=1)
        
        # 检查 adversarial
        is_adv = preds.ne(self.true_label)

        if is_adv.any():
            diff = x - self.original
            rmse = torch.sqrt(
                torch.mean(diff.view(diff.shape[0], -1) ** 2, dim=1)
            )

            # Take the best (minimum RMSE) in the batch
            rmse_val, idx = rmse.min(dim=0)
            rmse_val = rmse_val.item()

            # ---- 4. Update best-so-far strictly by RMSE ----
            if rmse_val < self.best_rmse:
                self.best_rmse = rmse_val
                self.best_adv = x[idx : idx + 1].detach().clone()

            # ---- 5. Triangle-Attack-style early stop ----
            if rmse_val <= self.rmse_threshold:
                self.success = True
                raise StopIteration(
                    f"RMSE threshold reached: {rmse_val:.6f} <= {self.rmse_threshold}"
                )
        return logits

class NormalizedModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        x = (x - mean) / std
        return self.model(x)



def run_attack_and_collect_stats(
    attack,
    attack_name: str,
    images: torch.Tensor,
    labels: torch.Tensor,
    wrapped_model: torch.nn.Module,
    max_queries: int,
    rmse_threshold: float,
    device: torch.device,
):
    """
    Run a decision-based attack per image and collect dataset-level statistics
    (Triangle Attack Table 1 style).

    Returns:
        dict with keys:
            - success_rate
            - mean_l2
            - mean_queries
            - num_images
    """

    success_list = []
    l2_list = []
    query_list = []

    num_images = images.shape[0]

    for i in range(num_images):
        img = images[i : i + 1].to(device)
        label = labels[i : i + 1].to(device)

        # ---- Query + RMSE aware wrapper ----
        qlm = QueryRMSELimitedModel(
            model=wrapped_model,
            max_queries=max_queries,
            original=img,
            true_label=label,
            rmse_threshold=rmse_threshold,
        )

        fmodel = PyTorchModel(qlm, bounds=(0, 1), device=device)

        adv = None
        try:
            adv = attack.run(
                fmodel,
                img,
                Misclassification(label),
            )
        except StopIteration:
            # early stop (success or budget exhausted)
            adv = qlm.best_adv

        # ---- Record per-image result ----
        if qlm.success and adv is not None:
            l2_val = torch.norm(
                (adv - img).view(1, -1), p=2
            ).item()

            success_list.append(1)
            l2_list.append(l2_val)
        else:
            success_list.append(0)

        query_list.append(qlm.queries)

    # ---- Dataset-level aggregation ----
    success_array = np.array(success_list)
    query_array = np.array(query_list)

    success_rate = success_array.mean()
    mean_queries = query_array.mean()

    if success_array.sum() > 0:
        mean_l2 = float(np.mean(l2_list))
    else:
        mean_l2 = float("nan")

    # ---- Pretty print (optional but useful) ----
    print(f"{attack_name} results:")
    print(f"  Number of images: {num_images}")
    print(f"  Success rate: {success_rate * 100:.2f}%")
    print(f"  Mean L2 (successful): {mean_l2:.4f}")
    print(f"  Mean queries: {mean_queries:.1f}")
    print("--------------------------------------")

    return {
        "attack": attack_name,
        "num_images": num_images,
        "success_rate": success_rate,
        "mean_l2": mean_l2,
        "mean_queries": mean_queries,
    }

        
# def evaluate_adversarial(
#     adv,
#     original,
#     model,
#     true_labels,
#     device,
#     attack_name,
#     eps_check=1e-6,
# ):
#     """
#     Works for both single image (B=1) and batch (B>1).
#     """

#     if adv is None:
#         return {
#             "preds": None,
#             "l2": None,
#             "success": torch.tensor([False]),
#             "success_rate": 0.0,
#         }

#     adv = adv.to(device)
#     original = original.to(device)
#     true_labels = true_labels.to(device)

#     # Safety check
#     if adv.shape != original.shape:
#         raise ValueError(
#             f"{attack_name}: shape mismatch "
#             f"adv {adv.shape} vs original {original.shape}"
#         )

#     with torch.no_grad():
#         preds = model(adv).argmax(dim=1)  # [B]

#     diff = adv - original
#     l2 = torch.norm(diff.view(diff.shape[0], -1), dim=1)  # [B]

#     success = preds.ne(true_labels)  # [B]

#     print(f"{attack_name} results:")
#     print(f"  Batch size: {adv.shape[0]}")
#     print(f"  Success rate: {success.float().mean().item() * 100:.2f}%")

#     if success.any():
#         print(f"  Mean L2 (successful): {l2[success].mean().item():.4f}")
#     else:
#         print("  No successful attacks")

#     return {
#         "preds": preds,            # [B]
#         "l2": l2,                  # [B]
#         "success": success,        # [B]
#         "success_rate": success.float().mean().item(),
#     }
