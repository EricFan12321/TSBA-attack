# A Foolbox-style implementation skeleton for the LineWalker attack.
#
# This implements LineWalker as a MinimizationAttack so it integrates with
# Foolbox's Criterion/Model/ep abstractions (like HopSkipJumpAttack does).
#
# It is focused on clarity and correctness of the API. The core ideas from your
# original LineWalker.py are preserved (initial adversarial search, binary
# search to the boundary, neighborhood sampling + linear classifier to obtain
# a local normal, projection to tangent, stepping along tangent). The heavy
# parts (SVM fitting, optional PCA) are implemented but you can tune or replace
# them easily.
#
# NOTE: This file is a complete implementation skeleton intended to be dropped
# into a Foolbox-style codebase. It assumes eagerpy (ep), numpy, and scikit-learn
# are available. It aims to:
#  - Use get_is_adversarial(...) for correct query accounting.
#  - Vectorize neighbor queries to reduce Python overhead.
#  - Support both targeted and untargeted attacks via the Criterion API.
#  - Support init_attack (MinimizationAttack) or starting_points.
#
# Before using in production, review hyperparameters, run experiments on CIFAR,
# and consider dimensionality reduction for large inputs (ImageNet).
#
from typing import Optional, Union, Any, Callable, List
from typing_extensions import Literal
import logging
import math

import eagerpy as ep
import numpy as np

from ..attacks import LinearSearchBlendedUniformNoiseAttack
from ..tensorboard import TensorBoard
from ..models import Model
from ..criteria import Criterion
from ..distances import l1, l2, linf
from ..devutils import atleast_kd, flatten

from .base import MinimizationAttack, get_is_adversarial, get_criterion, raise_if_kwargs, T
from .base import verify_input_bounds

# sklearn is used for a simple linear separator fit on the neighborhood points.
# PCA is optional and used to reduce dimensionality for high-dim inputs.
try:
    from sklearn.svm import LinearSVC
    from sklearn.decomposition import PCA
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False
    LinearSVC = None
    PCA = None


class LineWalkerAttack(MinimizationAttack):
    """LineWalker attack implemented as a MinimizationAttack.

    High level:
    - Find an initial adversarial point (init_attack.run or provided starting_points).
    - Binary-search the segment to get close to the decision boundary.
    - Sample neighbors around the boundary point and label them (vectorized queries).
    - Fit a linear separator (SVM / LinearSVC) in the flattened pixel space (optionally after PCA).
    - Use the separator weights as an estimated boundary normal, compute the tangent
      direction by projecting (x_orig - x_adv) onto the tangent, step along tangent
      and accept steps that stay adversarial. Binary-search when needed.

    Args:
        init_attack: optional MinimizationAttack to find starting adversarials.
        sigma_init: noise std for random initialization search (if init_attack is None).
        sigma_neighbors: noise std for neighborhood sampling.
        eta: step size along the estimated tangent direction (as fraction of distance).
        num_neighbors: number of neighbor samples for boundary estimation (per iteration).
        pca_components: if not None and sklearn available, reduce to this many PCA dims before fitting linear classifier.
        max_queries: optional global query budget per input (not strictly enforced here
                     because Foolbox typically handles early_stop externally).
        max_iter: number of LineWalker iterations after initialization.
        epsilon_proj: if projected tangent norm is below this, stop.
        tolerance: binary search tolerance when projecting to boundary.
        tensorboard: path or False to disable.
        constraint: "l2" or "linf", determining distance used.
    """

    distance = l1

    def __init__(
        self,
        init_attack: Optional[MinimizationAttack] = None,
        sigma_init: float = 0.05,
        sigma_neighbors: float = 0.02,
        eta: float = 0.05,
        num_neighbors: int = 200,
        pca_components: Optional[int] = 200,
        max_queries: Optional[int] = None,
        max_iter: int = 100,
        epsilon_proj: float = 1e-4,
        tolerance: float = 1e-5,
        tensorboard: Union[Literal[False], None, str] = False,
        constraint: Union[Literal["l2"], Literal["linf"]] = "l2",
    ):
        if init_attack is not None and not isinstance(init_attack, MinimizationAttack):
            raise NotImplementedError("init_attack must be a MinimizationAttack or None")

        self.init_attack = init_attack
        self.sigma_init = sigma_init
        self.sigma_neighbors = sigma_neighbors
        self.eta = eta
        self.num_neighbors = num_neighbors
        self.pca_components = pca_components if SKLEARN_AVAILABLE else None
        self.max_queries = max_queries
        self.max_iter = max_iter
        self.epsilon_proj = epsilon_proj
        self.tolerance = tolerance
        self.tensorboard = tensorboard
        self.constraint = constraint

        assert constraint in ("l2", "linf")
        if constraint == "l2":
            self.distance = l2
        else:
            self.distance = linf

    def run(
        self,
        model: Model,
        inputs: T,
        criterion: Union[Criterion, T],
        *,
        early_stop: Optional[float] = None,
        starting_points: Optional[T] = None,
        **kwargs: Any,
    ) -> T:
        raise_if_kwargs(kwargs)
        originals, restore_type = ep.astensor_(inputs)
        del inputs, kwargs

        verify_input_bounds(originals, model)

        criterion = get_criterion(criterion)
        is_adversarial = get_is_adversarial(criterion, model)

        # 1) Get starting adversarial points
        if starting_points is None:
            if self.init_attack is None:
                init_attack = LinearSearchBlendedUniformNoiseAttack(steps=50)
                logging.info(
                    f"No starting_points or init_attack provided; falling back to {init_attack!r}"
                )
            else:
                init_attack = self.init_attack
            x_advs = init_attack.run(model, originals, criterion, early_stop=early_stop)
        else:
            x_advs = ep.astensor(starting_points)

        # Validate starting points are adversarial
        is_adv = is_adversarial(x_advs)
        if not is_adv.all():
            failed = is_adv.logical_not().float32().sum()
            if starting_points is None:
                raise ValueError(f"init_attack failed for {failed} of {len(is_adv)} inputs")
            else:
                raise ValueError(f"{failed} of {len(is_adv)} starting_points are not adversarial")

        tb = TensorBoard(logdir=self.tensorboard)

        # Tighten initial points to the boundary
        x_advs = self._binary_search(is_adversarial, originals, x_advs)

        # distances to originals
        distances = self.distance(originals, x_advs)

        # Main LineWalker loop
        for step in range(self.max_iter):
            # compute delta used for neighbor sampling (like HSJA's select_delta)
            delta = self._select_delta(originals, distances, step)

            # estimate boundary normal using sampled neighbors (vectorized)
            normals = self._estimate_boundary(is_adversarial, x_advs, delta)

            # project d = x_orig - x_adv onto tangent (per-example)
            d = originals - x_advs
            d_proj = self._project_onto_tangent_batch(normals, d)

            # compute directions and normalized step sizes
            norms = ep.norms.l2(flatten(d_proj, keep=1), -1)
            # Avoid division by zero
            directions = d_proj / (atleast_kd(ep.expand_dims(norms + 1e-12, 1), d_proj.ndim))

            # if the projection is very small, consider re-binary-search + new normal
            small_proj_mask = norms <= self.epsilon_proj

            # propose new points: step size scaled by eta and current distance
            # use per-example step = eta * distances (so steps shrink as we get closer)
            step_size = atleast_kd(ep.expand_dims(self.eta * distances, 1), d_proj.ndim)
            proposals = ep.clip(x_advs + step_size * directions, 0.0, 1.0)

            # Ensure we query the model in batch: get mask of proposals that remain adversarial
            proposal_adv_mask = is_adversarial(proposals)

            # Accept proposals that stayed adversarial, otherwise keep old x_advs
            x_advs = ep.where(atleast_kd(proposal_adv_mask, x_advs.ndim), proposals, x_advs)

            # If many proposals succeeded, binary-search them back to boundary to tighten
            if ep.any(proposal_adv_mask):
                x_advs = self._binary_search(is_adversarial, originals, x_advs)

            distances = self.distance(originals, x_advs)

            # Optionally re-estimate normals for examples with small projection or where proposal failed
            if ep.any(small_proj_mask) or ep.any(proposal_adv_mask.logical_not()):
                # For simplicity, re-run one estimation step; in practice you can focus only on masked examples
                normals = self._estimate_boundary(is_adversarial, x_advs, delta)
                # After re-estimation we go to next iteration

            tb.histogram("norms", distances, step)

        return restore_type(x_advs)

    def _select_delta(self, originals: ep.Tensor, distances: ep.Tensor, step: int) -> ep.Tensor:
        # Strategy adapted from HSJA: delta scales with dimension & distance.
        if step == 0:
            return 0.1 * ep.ones_like(distances)
        d = int(np.prod(originals.shape[1:]))
        if self.constraint == "linf":
            theta = 1.0 / (d * d)
            return d * theta * distances
        else:
            theta = 1.0 / (d * np.sqrt(d))
            return np.sqrt(d) * theta * distances

    def _binary_search(
        self,
        is_adversarial: Callable[[ep.Tensor], ep.Tensor],
        originals: ep.Tensor,
        perturbed: ep.Tensor,
    ) -> ep.Tensor:
        """Binary search along lines from originals->perturbed to find boundary points."""
        # This implementation mirrors HSJA's behavior: we search for smallest alpha in [0,1]
        # such that (1-alpha)*orig + alpha*perturbed is adversarial.
        batch_size = len(perturbed)
        highs = ep.ones(perturbed, batch_size)
        lows = ep.zeros_like(highs)

        # choose threshold depending on input dimensionality
        d = int(np.prod(perturbed.shape[1:]))
        if self.constraint == "linf":
            thresholds = highs * (1.0 / (d * d))
        else:
            thresholds = highs * (1.0 / (d * math.sqrt(d)))

        old_mids = highs
        # loop until all highs-lows <= thresholds
        while ep.any(highs - lows > thresholds):
            mids = (lows + highs) / 2.0
            mids_perturbed = self._project(originals, perturbed, mids)
            is_adv = is_adversarial(mids_perturbed)
            highs = ep.where(is_adv, mids, highs)
            lows = ep.where(is_adv, lows, mids)

            reached = (old_mids == mids).all()
            old_mids = mids
            if reached:
                break

        res = self._project(originals, perturbed, highs)
        return res

    def _project(self, originals: ep.Tensor, perturbed: ep.Tensor, epsilons: ep.Tensor) -> ep.Tensor:
        eps = atleast_kd(epsilons, originals.ndim)
        if self.constraint == "linf":
            # clip per-coordinate perturbation to +/- eps
            perturbation = perturbed - originals
            clipped = ep.where(perturbation > eps, originals + eps, perturbed)
            clipped = ep.where(perturbation < -eps, originals - eps, clipped)
            return clipped
        else:
            # for L2 we perform convex combination: (1-eps)*orig + eps*perturbed
            return (1.0 - eps) * originals + eps * perturbed

    def _estimate_boundary(
        self,
        is_adversarial: Callable[[ep.Tensor], ep.Tensor],
        x_centers: ep.Tensor,
        delta: ep.Tensor,
    ) -> ep.Tensor:
        """Estimate a (per-example) boundary normal by sampling neighbors and fitting a linear classifier.

        Returns:
            normals: Tensor with same shape as x_centers (batch-wise normals).
        """
        batch_size = len(x_centers)
        # Determine how many neighbor samples per example we can take (we don't strictly enforce query budgets here)
        k = self.num_neighbors

        # noise shape: (k, batch, channels, H, W)
        noise_shape = (k,) + tuple(x_centers.shape)
        # Sample Gaussian (L2 style). For linf constraint, uniform noise in [-1,1] might be preferable.
        if self.constraint == "l2":
            rv = ep.normal(x_centers, noise_shape)
            # normalize each sample to unit l2
            rv = rv / (atleast_kd(ep.norms.l2(flatten(rv, keep=1), -1), rv.ndim) + 1e-12)
        else:
            rv = ep.uniform(x_centers, low=-1, high=1, shape=noise_shape)
            rv = rv / (atleast_kd(ep.norms.l2(flatten(rv, keep=1), -1), rv.ndim) + 1e-12)

        # scaled_rv = delta * rv  (delta has shape [batch])
        scaled_rv = atleast_kd(ep.expand_dims(delta, 0), rv.ndim) * rv
        perturbed = ep.clip(ep.expand_dims(x_centers, 0) + scaled_rv, 0.0, 1.0)

        # Query model in batch for all neighbors: shape (k, batch) boolean adversarial
        # is_adversarial accepts tensor of shape (k*batch, ...) sometimes; we call per-k slice to be safe and vectorized.
        # reshape to (k*batch, ...)
        perturbed_flat = perturbed.reshape((k * batch_size,) + tuple(x_centers.shape[1:]))
        decisions = is_adversarial(perturbed_flat)
        decisions = decisions.reshape((k, batch_size))

        normals_list = []

        # For each example, collect neighbor vectors and labels and fit linear classifier
        perturbed_np = perturbed_flat.numpy() if hasattr(perturbed_flat, "numpy") else perturbed_flat.raw
        decisions_np = decisions.numpy()

        # If sklearn unavailable, fallback to simple finite-difference-like normal (mean over labeled differences).
        for i in range(batch_size):
            # indices of the k samples for this example are at positions i, i+batch, i+2*batch, ...
            idxs = np.arange(i, k * batch_size, batch_size)
            samples_i = perturbed_np[idxs].reshape((k, -1))  # shape (k, dim)
            labels_i = decisions_np[:, i].astype(np.int32)  # shape (k,)

            # Try to fit linear classifier if sklearn available and we have at least two classes present
            normal = None
            if SKLEARN_AVAILABLE and len(np.unique(labels_i)) >= 2:
                X = samples_i
                y = labels_i
                # Optional PCA to reduce dimensionality for speed/stability
                if self.pca_components is not None and PCA is not None and X.shape[1] > self.pca_components:
                    try:
                        pca = PCA(n_components=self.pca_components, svd_solver="randomized")
                        X_red = pca.fit_transform(X)
                    except Exception:
                        X_red = X
                else:
                    X_red = X
                try:
                    clf = LinearSVC(C=0.1, max_iter=2000, dual=False)
                    clf.fit(X_red, y)
                    coef = clf.coef_.ravel()
                    # If PCA was used, map coef back to original space approximatively via PCA.components_
                    if self.pca_components is not None and PCA is not None and X.shape[1] > self.pca_components and 'pca' in locals() and hasattr(pca, "components_"):
                        coef = pca.components_.T.dot(coef)
                    normal = ep.astensor(coef.reshape(x_centers.shape[1:]))
                except Exception as e:
                    logging.debug("LinearSVC failed, falling back to mean-diff normal: %s", e)
                    normal = None

            if normal is None:
                # fallback: compute mean of adversarial neighbors minus mean of non-adversarial neighbors
                pos = samples_i[labels_i == 1]
                neg = samples_i[labels_i == 0]
                if len(pos) > 0 and len(neg) > 0:
                    mean_pos = pos.mean(axis=0)
                    mean_neg = neg.mean(axis=0)
                    vec = mean_pos - mean_neg
                elif len(pos) > 0:
                    vec = pos.mean(axis=0) - samples_i.mean(axis=0)
                elif len(neg) > 0:
                    vec = samples_i.mean(axis=0) - neg.mean(axis=0)
                else:
                    vec = np.random.randn(samples_i.shape[1]).astype(np.float32)
                normal = ep.astensor(vec.reshape(x_centers.shape[1:]))

            # normalize normal
            normal = normal / (ep.norms.l2(flatten(normal), -1) + 1e-12)
            normals_list.append(normal)

        normals = ep.stack(normals_list, 0)
        return normals

    def _project_onto_tangent_batch(self, normals: ep.Tensor, d: ep.Tensor) -> ep.Tensor:
        # normals: [batch, C, H, W]; d: [batch, C, H, W]
        # projection: d - w * (w·d) / ||w||^2  (normals are normalized, so denom ~1)
        w_flat = flatten(normals, keep=1)
        d_flat = flatten(d, keep=1)
        # dot per example
        dots = ep.sum(w_flat * d_flat, axis=-1, keepdims=True)
        w_flat_norm_sq = ep.sum(w_flat * w_flat, axis=-1, keepdims=True) + 1e-12
        proj_flat = d_flat - (atleast_kd(dots / w_flat_norm_sq, d_flat.ndim) * w_flat)
        proj = proj_flat.reshape(d.shape)
        return proj
