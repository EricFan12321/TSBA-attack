import torch
import torch.nn as nn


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
        
def evaluate_adversarial(
    adv,
    original,
    model,
    true_labels,
    device,
    attack_name,
    eps_check=1e-6,
):
    """
    Works for both single image (B=1) and batch (B>1).
    """

    if adv is None:
        return {
            "preds": None,
            "l2": None,
            "success": torch.tensor([False]),
            "success_rate": 0.0,
        }

    adv = adv.to(device)
    original = original.to(device)
    true_labels = true_labels.to(device)

    # Safety check
    if adv.shape != original.shape:
        raise ValueError(
            f"{attack_name}: shape mismatch "
            f"adv {adv.shape} vs original {original.shape}"
        )

    with torch.no_grad():
        preds = model(adv).argmax(dim=1)  # [B]

    diff = adv - original
    l2 = torch.norm(diff.view(diff.shape[0], -1), dim=1)  # [B]

    success = preds.ne(true_labels)  # [B]

    print(f"{attack_name} results:")
    print(f"  Batch size: {adv.shape[0]}")
    print(f"  Success rate: {success.float().mean().item() * 100:.2f}%")

    if success.any():
        print(f"  Mean L2 (successful): {l2[success].mean().item():.4f}")
    else:
        print("  No successful attacks")

    return {
        "preds": preds,            # [B]
        "l2": l2,                  # [B]
        "success": success,        # [B]
        "success_rate": success.float().mean().item(),
    }
