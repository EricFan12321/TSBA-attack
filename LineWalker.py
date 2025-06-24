import torch
import numpy as np
from sklearn.svm import SVC

# This is to show the git connection is successful
## Example of using linewalker attack
# attack = LineWalker()
# adv_images = attack(fmodel, images, labels)

# Variables----------------------------------------------------------------------------
# sigma1: the amplitude of the noise for initialization
# sigma2: the radius of circle where we sample the neighbors
# sigma3: the constant of the probe step to check whether the current adversarial example is close to the decision boundary
# eta: scaling constant for updating step
# queries: count how many queries have been used until now
# max_queries: query budget
# max_iter:  maximum of iterations
# epsilon_proj: step threshold (if the update step is smaller than this, that means this direction is inefficient)
# num_neighbors: the number of neighbors we sample around the current adversarial example)
class LineWalker:
    def __init__(self, sigma1=0.01,sigma2=0.01,sigma3=0.01, eta=0.01, queries = None, max_queries=10000, max_iter=100, max_steps=50,
                 epsilon_proj=1e-4,min_neighbors =10, num_neighbors=50,tolerance=1e-5, device="cuda"):
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.sigma3 = sigma3
        self.eta = eta
        self.queries = queries
        self.max_queries = max_queries
        self.max_iter = max_iter
        self.max_steps = max_steps
        self.epsilon_proj = epsilon_proj
        self.min_neighbors = min_neighbors
        self.num_neighbors = num_neighbors
        self.tolerance = tolerance
        self.device = device

    def __call__(self, fmodel, images, labels):
        """
        Callable interface compatible with Foolbox attacks.
        fmodel: foolbox.PyTorchModel
        images: torch.Tensor of shape (B, C, H, W)
        labels: torch.Tensor of shape (B,)
        """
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
            delta = self.sigma1 * torch.randn_like(x).to(self.device)
            x = x_orig + delta
            if self.queries > self.max_queries:
               self.queries += 1
        return x

    def check_budget(self):
      return self.max_queries - self.queries


    ################## Functions that need to use queries  ##############################################

    # query number: 1 fixed query
    def is_adversarial(self, fmodel, x, label):
        self.queries += 1
        return self.predict(fmodel, x) != label

    # query number: adaptive queries
    def binary_search(self, fmodel, x_adv, x_orig, label, max_steps=50, tolerance=1e-5):
        """
        Perform adaptive binary search between x_orig and x_adv to move close to the decision boundary.
        Stops early if convergence tolerance is reached.
        """
        low, high = 0.0, 1.0
        steps = 0
        while steps < max_steps:
            if self.check_budget()> 0:
              mid = (low + high) / 2.0
              x_mid = (1 - mid) * x_orig + mid * x_adv
              steps += 1
              if self.is_adversarial(fmodel, x_mid, label):
                  high = mid
              else:
                  low = mid

              if abs(high - low) < tolerance:
                  break
            else:
              break
        x_boundary = (1 - high) * x_orig + high * x_adv
        return x_boundary


    # queries number : adaptive queries
    def estimate_boundary(self, fmodel, x_center, label):
        self.num_neighbors = min(self.num_neighbors, self.check_budget())
        neighbors = x_center + self.sigma2 * torch.randn(self.num_neighbors, *x_center.shape[1:]).to(self.device)
        labels = torch.tensor([
            int(self.is_adversarial(fmodel, x.unsqueeze(0), label)) for x in neighbors
        ])
        x_flat = neighbors.view(self.num_neighbors, -1).cpu().numpy()
        y_flat = labels.cpu().numpy()
        svm = SVC(kernel='linear', C=1.0)
        svm.fit(x_flat, y_flat)
        w = torch.tensor(svm.coef_, dtype=torch.float32).view_as(x_center).to(self.device)

        return w, neighbors

    # query number: 1 fixed query
    def try_update(self, fmodel, x, label, direction): # (√)
        """
        Attempts to update x along the given direction.
        Only accepts the update if the new point remains adversarial.
        """
        x_new = x + self.eta * direction
        if self.is_adversarial(fmodel, x_new, label):
            return x_new.detach(), True
        else:
            return x.detach(), False

    # query number: 1 fixed query
    def is_close_to_boundary(self, fmodel, x, x_orig, label): # (√)
        """
        Check if x is too close to the true decision boundary by probing slightly toward x_orig.
        Returns True if crossing the boundary, meaning x is very close to it.
        """
        d = x_orig - x
        if torch.norm(d) < 1e-10:  # Avoid division by zero
            return True

        probe = x + self.sigma3 * d / torch.norm(d)
        self.queries += 1
        return not self.is_adversarial(fmodel, probe, label)



    def run(self, fmodel, x_orig, label):
        x = x_orig.clone().detach().to(self.device)
        self.queries = 0

        # --- Initialization ---
        x = self.get_initial_adv(fmodel, x, label)

        # --- Move to boundary ---
        x = self.binary_search(fmodel, x, x_orig, label)


        # --- Estimate boundary ---
        w = self.estimate_boundary(fmodel, x, label)

        # --- Iterative Updates ---
        for t in range(self.max_iter):
            d = x_orig - x          # distance between (original image, current adv)
            d_proj = self.project_onto_tangent(w, d)     # projected distance on the estimated boundary
            direction = d_proj / (torch.norm(d_proj) + 1e-10)

            if torch.norm(d_proj) < self.epsilon_proj or not self.is_adversarial(model, x, label): # check if the update along current direction is not working(query: +1)

                # check if the current adv example is close to the true boundary (query+1)
                if self.is_close_to_boundary(fmodel, x, x_orig, label):
                    break

                # --- Move to boundary ---                                        (query+n)
                x = self.binary_search(fmodel, x, x_orig, label)

                #----Check the precondition for boundary estimation------
                if self.check_budget() < self.min_neighbors:
                    return x.detach(), self.queries

                # --- Estimate new update direction ---                            (query +m)
                w = self.estimate_boundary(fmodel, x, label)
                d_proj = self.project_onto_tangent(w, d)     # projected distance on the estimated boundary
                direction = d_proj / (torch.norm(d_proj) + 1e-10)


            # --- Update along estimated direction ---
            x, updated = self.try_update(fmodel, x, label, direction)   #  (query+1)


        return x.detach()
