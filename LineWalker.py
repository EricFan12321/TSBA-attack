import torch
import numpy as np
from sklearn.svm import SVC

"""
Parameters:
sigma1: Standard deviation of the random noise added to the original image for generating the initial adversarial example.
sigma2: Standard deviation of the random noise used to generate neighbor samples around the current adversarial example for boundary estimation.
sigma3: Scaling factor for probing towards the original image from the current adversarial example to check proximity to the decision boundary.
eta: Step size used to update the adversarial example along the estimated boundary direction.
max_queries: Maximum number of model queries allowed per image (the query budget).
max_iter: Maximum number of update iterations along the estimated boundary direction during the main attack loop.
max_steps: Maximum number of steps for binary search to find a point close to the decision boundary.
epsilon_proj: Threshold for the minimum norm of the projected update direction; if below, boundary is considered sufficiently reached.
min_neighbors: Minimum number of neighbors required for boundary estimation, specifically checked before the final boundary estimation iteration.
num_neighbors:  Number of neighbor samples generated for SVM-based boundary estimation.
tolerance: Precision threshold for the binary search when locating a point near the decision boundary. 
           The binary search stops when the difference between upper and lower bounds becomes smaller than this value.
"""

class LineWalker:
    def __init__(self, sigma1=0.01, sigma2=0.01, sigma3=0.01, eta=0.01, queries=None, max_queries=10000,
                 max_iter=100, max_steps=50, epsilon_proj=1e-4, min_neighbors=10, num_neighbors=50,
                 tolerance=1e-5, device="cuda"):
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.sigma3 = sigma3
        self.eta = eta
        self.queries = 0 if queries is None else queries
        self.max_queries = max_queries
        self.max_iter = max_iter
        self.max_steps = max_steps
        self.epsilon_proj = epsilon_proj
        self.min_neighbors = min_neighbors
        self.num_neighbors = num_neighbors
        self.tolerance = tolerance
        self.device = device

    def __call__(self, fmodel, images, labels):
        adv_examples = []
        for x, y in zip(images, labels):
            x_adv, _ = self.run(fmodel, x.unsqueeze(0).to(self.device), y.to(self.device))
            adv_examples.append(x_adv)
        return torch.cat(adv_examples, dim=0)

    def predict(self, fmodel, x):
        with torch.no_grad():
            return fmodel(x).argmax(1)

    def project_onto_tangent(self, w, d):
        w_flat = w.view(-1)
        d_flat = d.view(-1)
        w_dot_d = torch.dot(w_flat, d_flat)
        proj = d - w * w_dot_d / (w_flat.norm()**2 + 1e-10)
        return proj

    def get_initial_adv(self, fmodel, x_orig, label):
        x = x_orig.clone().detach().to(self.device)
        while not self.is_adversarial(fmodel, x, label):
            if self.queries >= self.max_queries:
                break
            delta = self.sigma1 * torch.randn_like(x).to(self.device)
            x = x_orig + delta
        return x

    def check_budget(self):
        return self.max_queries - self.queries

    def is_adversarial(self, fmodel, x, label):
        self.queries += 1
        return self.predict(fmodel, x) != label

    def binary_search(self, fmodel, x_adv, x_orig, label, max_steps=50, tolerance=1e-5):
        low, high = 0.0, 1.0
        steps = 0
        while steps < max_steps:
            if self.check_budget() <= 0:
                break
            mid = (low + high) / 2.0
            x_mid = (1 - mid) * x_orig + mid * x_adv
            steps += 1
            if self.is_adversarial(fmodel, x_mid, label):
                high = mid
            else:
                low = mid
            if abs(high - low) < tolerance:
                break
        x_boundary = (1 - high) * x_orig + high * x_adv
        return x_boundary

    def estimate_boundary(self, fmodel, x_center, label):
        num_neighbors = min(self.num_neighbors, self.check_budget())
        neighbors = x_center + self.sigma2 * torch.randn(num_neighbors, *x_center.shape[1:]).to(self.device)

        labels = []
        for x in neighbors:
            labels.append(int(self.is_adversarial(fmodel, x.unsqueeze(0), label)))

        x_flat = neighbors.view(num_neighbors, -1).cpu().numpy()
        y_flat = np.array(labels)

        try:
            svm = SVC(kernel='linear', C=1.0)
            svm.fit(x_flat, y_flat)
            w = torch.tensor(svm.coef_, dtype=torch.float32).view_as(x_center).to(self.device)
        except Exception as e:
            print(f"SVM failed, falling back to random direction: {e}")
            w = torch.randn_like(x_center)

        return w, neighbors

    def try_update(self, fmodel, x, label, direction):
        x_new = x + self.eta * direction
        if self.is_adversarial(fmodel, x_new, label):
            return x_new.detach(), True
        else:
            return x.detach(), False

    def is_close_to_boundary(self, fmodel, x, x_orig, label):
        d = x_orig - x
        if torch.norm(d) < 1e-10:
            return True
        probe = x + self.sigma3 * d / torch.norm(d)
        self.queries += 1
        return not self.is_adversarial(fmodel, probe, label)

    def run(self, fmodel, x_orig, label):
        x = x_orig.clone().detach().to(self.device)
        self.queries = 0

        x = self.get_initial_adv(fmodel, x, label)

        if not self.is_adversarial(fmodel, x, label):
            print("Failed to find initial adversarial example within query budget.")
            return x_orig.detach(), self.queries

        x = self.binary_search(fmodel, x, x_orig, label)

        w, _ = self.estimate_boundary(fmodel, x, label)

        for t in range(self.max_iter):
            d = x_orig - x
            d_proj = self.project_onto_tangent(w, d)
            direction = d_proj / (torch.norm(d_proj) + 1e-10)

            if torch.norm(d_proj) < self.epsilon_proj or not self.is_adversarial(fmodel, x, label):
                if self.is_close_to_boundary(fmodel, x, x_orig, label):
                    break
                x = self.binary_search(fmodel, x, x_orig, label)

                if self.check_budget() < self.min_neighbors:
                    break

                w, _ = self.estimate_boundary(fmodel, x, label)
                d_proj = self.project_onto_tangent(w, d)
                direction = d_proj / (torch.norm(d_proj) + 1e-10)

            x, _ = self.try_update(fmodel, x, label, direction)

        return x.detach(), self.queries


