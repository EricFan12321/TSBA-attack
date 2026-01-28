import torch
import torch.nn as nn
import numpy as np
import os

from foolbox import PyTorchModel
from foolbox.criteria import Misclassification
from typing import Tuple
from torchvision.utils import save_image



def save_tensor_image(
    img: torch.Tensor,
    save_path: str,
):
    """
    Save a single image tensor to disk.

    Args:
        img: Tensor of shape [1, 3, H, W] or [3, H, W], range [0, 1]
        save_path: Path ending with .png
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if img.dim() == 4:
        img = img.squeeze(0)

    save_image(img.clamp(0, 1), save_path)





# (batch-safe：batchsize>1)
@torch.no_grad()
def select_k_shared_correct_images(loader, models, k, device):
    selected_images = []
    selected_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # mask of samples that are correct for all models
        correct_mask = torch.ones(labels.size(0), dtype=torch.bool, device=device)

        for model in models:
            preds = model(images).argmax(dim=1)
            correct_mask &= (preds == labels)

        # collect individual samples
        for i in range(labels.size(0)):
            if correct_mask[i]:
                selected_images.append(images[i:i+1].cpu())
                selected_labels.append(labels[i:i+1].cpu())

                if len(selected_images) >= k:
                    images_out = torch.cat(selected_images, dim=0)
                    labels_out = torch.cat(selected_labels, dim=0)
                    return images_out, labels_out

    raise RuntimeError(f"Only found {len(selected_images)} shared-correct images, but k={k}.")



class QueryRMSELimitedModel(torch.nn.Module):
    """
    A query-limited wrapper that:
    - counts model queries
    - tracks best adversarial example by RMSE
    - tracks RMSE-based success (QEBA-style)
    - does NOT redefine hard-label success
    """

    def __init__(self, model, max_queries, original, true_label, rmse_threshold):
        super().__init__()
        self.model = model
        self.max_queries = max_queries
        self.original = original.detach()
        self.true_label = true_label.detach()
        self.rmse_threshold = rmse_threshold

        # bookkeeping
        self.queries = 0
        self.best_adv = None
        self.best_rmse = float("inf")

        # evaluation flags (DO NOT mix them)
        self.rmse_success = False
        self.query_exhausted = False

        # ⭐ NEW: record first success query
        self.first_success_query = None

    def forward(self, x):
        """
        Forward pass with query counting.
        This function NEVER decides hard-label success.
        """

        # ---- query counting ----
        batch_size = x.shape[0]
        self.queries += batch_size

        if self.queries > self.max_queries:
            self.query_exhausted = True
            raise StopIteration(
                f"Query budget exceeded: {self.queries} > {self.max_queries}"
            )

        # ---- model inference ----
        logits = self.model(x)
        preds = logits.argmax(dim=1)

        # ---- check adversarial samples ----
        is_adv = preds.ne(self.true_label)

        if is_adv.any():
            # compute RMSE per sample
            diff = x - self.original
            rmse = torch.sqrt(
                torch.mean(diff.view(diff.shape[0], -1) ** 2, dim=1)
            )

            # take best RMSE adversarial in batch
            rmse_adv = rmse[is_adv]
            rmse_val, idx_local = rmse_adv.min(dim=0)
            rmse_val = rmse_val.item()

            idx_global = torch.where(is_adv)[0][idx_local]

            # update best adversarial example
            if rmse_val < self.best_rmse:
                self.best_rmse = rmse_val
                self.best_adv = x[idx_global : idx_global + 1].detach().clone()

            # mark RMSE success (QEBA-style)
            if rmse_val <= self.rmse_threshold:
                self.rmse_success = True
                # IMPORTANT: do NOT stop the attack here
                # ⭐ record first success query (ONLY ONCE)
                if self.first_success_query is None:
                    self.first_success_query = self.queries

        return logits



# class QueryRMSELimitedModel(torch.nn.Module):
#     def __init__(self, model, max_queries, original, true_label, rmse_threshold):
#         super().__init__()
#         self.model = model
#         self.max_queries = max_queries
#         self.original = original.detach()
#         self.true_label = true_label.detach()
#         self.rmse_threshold = rmse_threshold

#         self.queries = 0
#         self.best_adv = None
#         self.success = False
#         self.best_rmse = float("inf")

#     def forward(self, x):
#         # assert x.shape[0] == 1, "QueryRMSELimitedModel assumes batch_size = 1"
#         self.queries += 1
#         # batch_size = x.shape[0]
#         # self.queries += batch_size

#         if self.queries > self.max_queries:
#             raise StopIteration(
#                 f"Query budget exceeded: {self.queries} > {self.max_queries}"
#             )

#         logits = self.model(x)
#         preds = logits.argmax(dim=1)
#         is_adv = preds.ne(self.true_label)

#         if is_adv.any():
#             diff = x - self.original
#             rmse = torch.sqrt(
#                 torch.mean(diff.view(diff.shape[0], -1) ** 2, dim=1)
#             )

#             # Take the best (minimum RMSE) in the batch
#             rmse_val, idx = rmse.min(dim=0)
#             rmse_val = rmse_val.item()

#             # ---- 4. Update best-so-far strictly by RMSE ----
#             if rmse_val < self.best_rmse:
#                 self.best_rmse = rmse_val
#                 self.best_adv = x[idx : idx + 1].detach().clone()

#             # ---- 5. Triangle-Attack-style early stop ----
#             if rmse_val <= self.rmse_threshold:
#                 self.success = True
#                 raise StopIteration(
#                     f"RMSE threshold reached: {rmse_val:.6f} <= {self.rmse_threshold}"
#                 )
#         return logits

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

def run_attack_and_collect_stats(
    attack,
    attack_name: str,
    images: torch.Tensor,
    labels: torch.Tensor,
    wrapped_model: torch.nn.Module,
    max_queries: int,
    rmse_threshold: float,
    device: torch.device,
    save_adv_dir: str = None,
):
    """
    Run a decision-based attack per image and collect statistics.

    Computes TWO success definitions:
      (1) hard-label success (standard HSJA / Boundary definition)
      (2) RMSE-constrained success (QEBA-style)

    Returns:
        dict with keys:
            - hard_success_rate
            - rmse_success_rate
            - mean_l2
            - mean_queries
            - num_images
    """

    hard_success_list = []
    rmse_success_list = []
    l2_list = []
    query_list = []
    queries_to_success = []


    num_images = images.shape[0]

    for i in range(num_images):
        img = images[i : i + 1].to(device)
        label = labels[i : i + 1].to(device)

        # ---- Query + RMSE aware wrapper (MEASUREMENT ONLY) ----
        qlm = QueryRMSELimitedModel(
            model=wrapped_model,
            max_queries=max_queries,
            original=img,
            true_label=label,
            rmse_threshold=rmse_threshold,
        )
        qlm.eval()

        fmodel = PyTorchModel(qlm, bounds=(0, 1), device=device)

        adv = None
        try:
            adv = attack.run(
                fmodel,
                img,
                Misclassification(label),
            )
        except StopIteration:
            # Attack stopped due to query budget or wrapper stop
            adv = qlm.best_adv

        # ---- Save best adversarial example (optional) ----
        if qlm.best_adv is not None and save_adv_dir is not None:
            save_path = (
                f"{save_adv_dir}/img_{i:03d}_label_{label.item()}.png"
            )
            save_tensor_image(qlm.best_adv.cpu(), save_path)

        # =====================================================
        #              CORRECT SUCCESS DEFINITIONS
        # =====================================================

        # ---- (1) Standard hard-label success ----
        hard_success = adv is not None
        hard_success_list.append(int(hard_success))

        # ---- (2) QEBA-style RMSE success ----
        rmse_success = hard_success and qlm.rmse_success
        rmse_success_list.append(int(rmse_success))

        # ---- L2 distortion (ONLY for hard successes) ----
        if hard_success:
            l2_val = torch.norm(
                (adv - img).view(1, -1), p=2
            ).item()
            l2_list.append(l2_val)

        # ---- Query count (always recorded) ----
        query_list.append(qlm.queries)
        
        # ---- Queries to RMSE success (or INF if never reached) ----
        if qlm.rmse_success:
            queries_to_success.append(qlm.first_success_query)
        else:
            queries_to_success.append(max_queries + 1)


    # =====================================================
    #               DATASET-LEVEL AGGREGATION
    # =====================================================

    hard_success_array = np.array(hard_success_list)
    rmse_success_array = np.array(rmse_success_list)
    query_array = np.array(query_list)
    queries_to_success = np.array(queries_to_success)
    successful_qts = queries_to_success[queries_to_success <= max_queries]
    
    if len(successful_qts) > 0:
        mean_qts = float(successful_qts.mean())
        median_qts = float(np.median(successful_qts))
    else:
        mean_qts = float("nan")
        median_qts = float("nan")


    hard_success_rate = hard_success_array.mean()
    rmse_success_rate = rmse_success_array.mean()
    mean_queries = query_array.mean()

    if hard_success_array.sum() > 0:
        mean_l2 = float(np.mean(l2_list))
    else:
        mean_l2 = float("nan")

    # ---- Pretty print ----
    print(f"{attack_name} results:")
    print(f"  Number of images: {num_images}")
    print(f"  Hard-label success rate: {hard_success_rate * 100:.2f}%")
    print(f"  RMSE≤{rmse_threshold} success rate: {rmse_success_rate * 100:.2f}%")
    print(f"  Mean L2 (hard successes): {mean_l2:.4f}")
    print(f"  Mean queries: {mean_queries:.1f}")
    print(f"  Mean queries to RMSE≤τ: {mean_qts:.1f}")
    print(f"  Median queries to RMSE≤τ: {median_qts:.1f}")
    print("--------------------------------------")

    return {
        "attack": attack_name,
        "num_images": num_images,
        "hard_success_rate": hard_success_rate,
        "rmse_success_rate": rmse_success_rate,
        "mean_l2": mean_l2,
        "mean_queries": mean_queries,
        "mean_queries_to_success": mean_qts,
        "median_queries_to_success": median_qts,
    }


# def run_attack_and_collect_stats(
#     attack,
#     attack_name: str,
#     images: torch.Tensor,
#     labels: torch.Tensor,
#     wrapped_model: torch.nn.Module,
#     max_queries: int,
#     rmse_threshold: float,
#     device: torch.device,
#     save_adv_dir: str = None,   # ★ 新增
# ):
#     """
#     Run a decision-based attack per image and collect dataset-level statistics
#     (Triangle Attack Table 1 style).

#     Returns:
#         dict with keys:
#             - success_rate
#             - mean_l2
#             - mean_queries
#             - num_images
#     """

#     success_list = []
#     l2_list = []
#     query_list = []

#     num_images = images.shape[0]

#     for i in range(num_images):
#         img = images[i : i + 1].to(device)
#         label = labels[i : i + 1].to(device)

#         # ---- Query + RMSE aware wrapper ----
#         qlm = QueryRMSELimitedModel(
#             model=wrapped_model,
#             max_queries=max_queries,
#             original=img,
#             true_label=label,
#             rmse_threshold=rmse_threshold,
#         )
#         qlm.eval() 
#         fmodel = PyTorchModel(qlm, bounds=(0, 1), device=device)

#         adv = None
#         try:
#             adv = attack.run(
#                 fmodel,
#                 img,
#                 Misclassification(label),
#             )
#         except StopIteration:
#             # early stop (success or budget exhausted)
#             adv = qlm.best_adv
#         # =========================================================
#         # <<< INSERT HERE: save best adversarial image >>>
#         # =========================================================
#         if qlm.best_adv is not None and save_adv_dir is not None:
#             save_path = (
#                 f"{save_adv_dir}/img_{i:03d}_label_{label.item()}.png"
#             )
#             save_tensor_image(qlm.best_adv.cpu(), save_path)

#         # ---- Record per-image result ----
#         if qlm.success and adv is not None:
#             l2_val = torch.norm(
#                 (adv - img).view(1, -1), p=2
#             ).item()

#             success_list.append(1)
#             l2_list.append(l2_val)
#         else:
#             success_list.append(0)

#         query_list.append(qlm.queries)

#     # ---- Dataset-level aggregation ----
#     success_array = np.array(success_list)
#     query_array = np.array(query_list)

#     success_rate = success_array.mean()
#     mean_queries = query_array.mean()

#     if success_array.sum() > 0:
#         mean_l2 = float(np.mean(l2_list))
#     else:
#         mean_l2 = float("nan")

#     # ---- Pretty print (optional but useful) ----
#     print(f"{attack_name} results:")
#     print(f"  Number of images: {num_images}")
#     print(f"  Success rate: {success_rate * 100:.2f}%")
#     print(f"  Mean L2 (successful): {mean_l2:.4f}")
#     print(f"  Mean queries: {mean_queries:.1f}")
#     print("--------------------------------------")

#     return {
#         "attack": attack_name,
#         "num_images": num_images,
#         "success_rate": success_rate,
#         "mean_l2": mean_l2,
#         "mean_queries": mean_queries,
#     }




def filter_correct_cifar10_images(
    testloader,
    wrapped_model: torch.nn.Module,
    k: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Filter correctly classified CIFAR-10 images.
    Select k images per class (10 classes).

    Args:
        testloader: DataLoader over CIFAR-10 test set.
        wrapped_model: Normalized classification model.
        k: Number of images per class.
        device: torch.device.

    Returns:
        images_filtered: Tensor of shape [10*k, 3, H, W]
        labels_filtered: Tensor of shape [10*k]
    """

    wrapped_model.eval()

    images_filtered = []
    labels_filtered = []

    class_counts = {i: 0 for i in range(10)}

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = wrapped_model(images)
            preds = outputs.argmax(dim=1)

            for img, label, pred in zip(images, labels, preds):
                class_id = label.item()

                if pred.item() == class_id and class_counts[class_id] < k:
                    images_filtered.append(img.cpu())
                    labels_filtered.append(label.cpu())
                    class_counts[class_id] += 1

            # stop when each class has k samples
            if all(count >= k for count in class_counts.values()):
                break

    if len(images_filtered) == 0:
        raise RuntimeError("No correctly classified CIFAR-10 images found.")

    images_filtered = torch.stack(images_filtered, dim=0)
    labels_filtered = torch.stack(labels_filtered, dim=0)

    return images_filtered, labels_filtered






from collections import defaultdict
from typing import Tuple
import torch

# (1)collect k images/class (2) works when batchsize=1 and >1
def filter_correct_imagenet_images(
    testloader,
    wrapped_model: torch.nn.Module,
    k: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Filter correctly classified ImageNet images.
    Collect up to k images per class.

    Args:
        testloader: DataLoader over ImageNet validation set.
                    batch_size can be >= 1.
        wrapped_model: Normalized classification model.
        k: Number of correctly classified images to collect per class.
        device: torch.device.

    Returns:
        images_filtered: Tensor of shape [N, 3, H, W]
        labels_filtered: Tensor of shape [N]
                         where N <= k * num_classes_scanned
    """

    wrapped_model.eval()

    images_filtered = []
    labels_filtered = []

    # track how many images collected per class
    class_counts = defaultdict(int)

    with torch.no_grad():
        for imgs, labels in testloader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            preds = wrapped_model(imgs).argmax(dim=1)

            for img, label, pred in zip(imgs, labels, preds):
                class_id = label.item()

                # skip if we already have k images for this class
                if class_counts[class_id] >= k:
                    continue

                # keep only correctly classified samples
                if pred.item() == class_id:
                    images_filtered.append(img.unsqueeze(0).cpu())
                    labels_filtered.append(label.unsqueeze(0).cpu())
                    class_counts[class_id] += 1

            # optional early stop:
            # if all seen classes already have k images, you may stop
            # (commented out because ImageNet has 1000 classes)
            # if all(count >= k for count in class_counts.values()):
            #     break

    if len(images_filtered) == 0:
        raise RuntimeError("No correctly classified ImageNet images found.")

    images_filtered = torch.cat(images_filtered, dim=0)
    labels_filtered = torch.cat(labels_filtered, dim=0)

    return images_filtered, labels_filtered


# # only works with batchsize=1
# def filter_correct_imagenet_images(              
#     testloader,
#     wrapped_model: torch.nn.Module,
#     k: int,
#     device: torch.device,
# ) -> Tuple[torch.Tensor, torch.Tensor]:
#     """
#     Filter k correctly classified ImageNet images,
#     one image per class.

#     Args:
#         testloader: DataLoader over ImageNet validation set (batch_size=1).
#         wrapped_model: Normalized classification model.
#         k: Number of distinct classes/images to collect.
#         device: torch.device.

#     Returns:
#         images_filtered: Tensor of shape [k, 3, H, W]
#         labels_filtered: Tensor of shape [k]
#     """

#     wrapped_model.eval()

#     images_filtered = []
#     labels_filtered = []
#     selected_classes = set()

#     with torch.no_grad():
#         for img, label in testloader:
#             img = img.to(device)
#             label = label.to(device)

#             class_id = label.item()

#             # skip if this class already selected
#             if class_id in selected_classes:
#                 continue

#             pred = wrapped_model(img).argmax(dim=1).item()

#             if pred == class_id:
#                 images_filtered.append(img.cpu())
#                 labels_filtered.append(label.cpu())
#                 selected_classes.add(class_id)

#             # stop once k distinct classes are collected
#             if len(selected_classes) >= k:
#                 break

#     if len(images_filtered) < k:
#         print(
#             f"Warning: only collected {len(images_filtered)} "
#             f"correctly classified images from distinct classes."
#         )

#     if len(images_filtered) == 0:
#         raise RuntimeError("No correctly classified ImageNet images found.")

#     images_filtered = torch.cat(images_filtered, dim=0)
#     labels_filtered = torch.cat(labels_filtered, dim=0)

#     return images_filtered, labels_filtered


def evaluate_model_accuracy(
    dataloader,
    wrapped_model: torch.nn.Module,
    device: torch.device,
) -> float:
    """
    Evaluate top-1 accuracy of a classification model.

    Args:
        dataloader: DataLoader for evaluation dataset.
        wrapped_model: Normalized classification model.
        device: torch.device.

    Returns:
        accuracy: float, accuracy in percentage.
    """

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



# def evaluate_model_accuracy(
#     dataloader,
#     wrapped_model: torch.nn.Module,
#     device: torch.device,
#     max_images: int | None = None,
# ) -> float:
#     """
#     Evaluate top-1 accuracy of a classification model.

#     Args:
#         dataloader: DataLoader for evaluation dataset.
#         wrapped_model: Normalized classification model.
#         device: torch.device.
#         max_images: Optional[int], maximum number of images to evaluate.
#                     If None, evaluate on the full dataloader.

#     Returns:
#         accuracy: float, accuracy in percentage.
#     """

#     wrapped_model.eval()

#     correct = 0
#     total = 0

#     with torch.no_grad():
#         for images, labels in dataloader:
#             images = images.to(device)
#             labels = labels.to(device)

#             preds = wrapped_model(images).argmax(dim=1)

#             batch_size = labels.size(0)

#             # If max_images is set, cap the batch
#             if max_images is not None and total + batch_size > max_images:
#                 valid = max_images - total
#                 if valid <= 0:
#                     break

#                 preds = preds[:valid]
#                 labels = labels[:valid]
#                 batch_size = valid

#             total += batch_size
#             correct += (preds == labels).sum().item()

#             if max_images is not None and total >= max_images:
#                 break

#     accuracy = 100.0 * correct / total
#     return accuracy



# def evaluate_accuracy(wrapped_model, dataloader, device, max_samples=10):
#     print("Using model:", wrapped_model.__class__.__name__)
#     wrapped_model.eval()
#     correct = 0
#     total = 0

#     with torch.no_grad():
#         for images, labels in dataloader:
#             images = images.to(device)
#             labels = labels.to(device)

#             outputs = wrapped_model(images)          # wrapped_model includes normalization
#             preds = outputs.argmax(dim=1)

#             correct += (preds == labels).sum().item()
#             total += labels.size(0)

#             if total >= max_samples:
#                 break

#     return correct / total


## works only when batchsize =1
# @torch.no_grad()
# def select_k_shared_correct_images(
#     loader,
#     models,     # list of wrapped models (NormalizedModel)
#     k,
#     device
# ):
#     """
#     Select k images that are correctly classified by ALL models.

#     Args:
#         loader: PyTorch DataLoader (batch_size=1 recommended)
#         models: list of wrapped models (already include normalization)
#         k: number of images to select
#         device: torch.device
#         max_trials: optional safety cap

#     Returns:
#         images: Tensor [k, 3, H, W]  (on CPU, unnormalized, in [0,1])
#         labels: Tensor [k]
#     """
#     selected_images = []
#     selected_labels = []

#     for images, labels in loader:
#         if len(selected_images) >= k:
#             break
#         images = images.to(device)
#         labels = labels.to(device)

#         all_correct = True
#         for model in models:
#             preds = model(images).argmax(dim=1)
#             if not torch.equal(preds, labels):
#                 all_correct = False
#                 break

#         if all_correct:
#             selected_images.append(images.cpu())
#             selected_labels.append(labels.cpu())

#     if len(selected_images) < k:
#         raise RuntimeError(
#             f"Only found {len(selected_images)} shared-correct images, "
#         )

#     images = torch.cat(selected_images, dim=0)
#     labels = torch.cat(selected_labels, dim=0)

#     return images, labels



