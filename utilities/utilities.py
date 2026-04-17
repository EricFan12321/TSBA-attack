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
    Paper-faithful query & RMSE tracking wrapper.

    - Counts model queries
    - Tracks best adversarial example by RMSE
    - Records first query where RMSE ≤ threshold
    - NEVER stops the attack
    - NEVER decides success during the run

    Success is evaluated post-hoc:
        first_success_query ≤ query_budget
    """

    def __init__(self, model, original, true_label, rmse_threshold):
        super().__init__()
        self.model = model
        self.original = original.detach()
        self.true_label = true_label.detach()
        self.rmse_threshold = rmse_threshold

        # query bookkeeping
        self.queries = 0

        # best adversarial tracking
        self.best_adv = None
        self.best_rmse = float("inf")

        # RMSE success tracking
        self.rmse_success = False
        self.first_success_query = None

    def forward(self, x):
        """
        Forward pass:
        - counts queries
        - logs adversarial examples
        - NEVER stops the attack
        """

        # ---- query counting ----
        batch_size = x.shape[0]
        self.queries += batch_size

        # ---- model inference ----
        logits = self.model(x)
        preds = logits.argmax(dim=1)

        # ---- detect adversarial samples ----
        is_adv = preds.ne(self.true_label)

        if is_adv.any():
            # RMSE computation (paper definition)
            diff = x - self.original
            rmse = torch.sqrt(
                torch.mean(diff.view(diff.shape[0], -1) ** 2, dim=1)
            )

            # choose best RMSE adversarial in batch
            rmse_adv = rmse[is_adv]
            rmse_val, idx_local = rmse_adv.min(dim=0)
            rmse_val = rmse_val.item()

            idx_global = torch.where(is_adv)[0][idx_local]

            # update best adversarial
            if rmse_val < self.best_rmse:
                self.best_rmse = rmse_val
                self.best_adv = (
                    x[idx_global : idx_global + 1]
                    .detach()
                    .clone()
                )

            # record first RMSE success (ONLY ONCE)
            if (
                rmse_val <= self.rmse_threshold
                and self.first_success_query is None
            ):
                self.rmse_success = True
                self.first_success_query = self.queries

        return logits

def run_attack_and_collect_stats(
    attack,
    attack_name: str,
    images: torch.Tensor,
    labels: torch.Tensor,
    wrapped_model: torch.nn.Module,
    query_budget: int,
    rmse_threshold: float,
    device: torch.device,
):
    """
    Scheme B evaluation (Triangle Attack protocol)

    Success = adversarial with RMSE ≤ threshold within query_budget
    """

    success_list = []
    query_list = []

    num_images = images.shape[0]

    for i in range(num_images):
        img = images[i : i + 1].to(device)
        label = labels[i : i + 1].to(device)

        # ---- Query tracker ----
        qlm = QueryRMSELimitedModel(
            model=wrapped_model,
            original=img,
            true_label=label,
            rmse_threshold=rmse_threshold,
        )
        qlm.eval()

        fmodel = PyTorchModel(qlm, bounds=(0, 1), device=device)

        # ---- run attack ----
        attack.run(
            fmodel,
            img,
            Misclassification(label),
        )

        # ---- success check ----
        if (
            qlm.rmse_success
            and qlm.first_success_query is not None
            and qlm.first_success_query <= query_budget
        ):
            success_list.append(1)
            query_list.append(qlm.first_success_query)
        else:
            success_list.append(0)

    # ---- metrics ----
    success_rate = float(np.mean(success_list))

    if len(query_list) > 0:
        median_queries = int(np.median(query_list))
    else:
        median_queries = None

    # ---- print ----
    print(
        f"{attack_name} | Q={query_budget} | "
        f"ASR: {success_rate * 100:.2f}% | "
        f"MedianQ: {median_queries}"
    )

    return {
        "attack": attack_name,
        "query_budget": query_budget,
        "success_rate": success_rate,
        "median_queries": median_queries,
        "num_images": num_images,
    }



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






