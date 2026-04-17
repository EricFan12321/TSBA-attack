import math
import eagerpy as ep
import numpy as np
from typing import Optional, Union, Any
from foolbox.attacks.base import MinimizationAttack, get_is_adversarial, get_criterion
from foolbox.models import Model
from foolbox.criteria import Criterion
from foolbox.attacks import LinearSearchBlendedUniformNoiseAttack
from foolbox.devutils import flatten, atleast_kd
from foolbox.distances import l2


class TSBABoundaryAttack(MinimizationAttack):
    """
    Tangent Subspace Boundary Attack (TSBA)

    Key features:
    - Binary search projection every iteration
    - Orthogonal (tangent-space) updates
    - Low-dimensional subspace sampling
    - No gradient estimation
    """

    def __init__(
        self,
        steps: int = 120,
        subspace_dim: int = 50,
        gamma: float = 1.0,
        init_attack: Optional[MinimizationAttack] = None,
    ):
        self.steps = steps
        self.subspace_dim = subspace_dim
        self.gamma = gamma
        self.init_attack = init_attack
        self.distance = l2

    # =========================================================
    # Main attack
    # =========================================================
    def run(
        self,
        model: Model,
        inputs,
        criterion: Union[Criterion, Any],
        *,
        starting_points=None,
        **kwargs,
    ):
        originals, restore_type = ep.astensor_(inputs)
        criterion = get_criterion(criterion)
        is_adversarial = get_is_adversarial(criterion, model)

        # -----------------------------------------------------
        # Initialization
        # -----------------------------------------------------
        if starting_points is None:
            init_attack = (
                self.init_attack
                if self.init_attack is not None
                else LinearSearchBlendedUniformNoiseAttack(steps=50)
            )
            x_advs = init_attack.run(model, originals, criterion)
        else:
            x_advs = ep.astensor(starting_points)

        if not ep.all(is_adversarial(x_advs)):
            raise ValueError("Initialization failed.")

        # Project to boundary
        x_advs = self._binary_search(is_adversarial, originals, x_advs)

        # -----------------------------------------------------
        # Main loop
        # -----------------------------------------------------
        for step in range(self.steps):

            # direction from original → boundary
            v = x_advs - originals

            # -------------------------------------------------
            # Low-dimensional subspace sampling
            # -------------------------------------------------
            delta = self._sample_subspace_noise(x_advs)

            # -------------------------------------------------
            # Tangent projection (orthogonal to v)
            # -------------------------------------------------
            delta = self._orthogonal_projection(delta, v)

            # normalize
            delta /= ep.norms.l2(atleast_kd(flatten(delta), delta.ndim)) + 1e-12

            # step size
            distances = self.distance(originals, x_advs)
            eps = distances / math.sqrt(step + 1)

            # update
            proposal = ep.clip(
                x_advs + atleast_kd(eps, x_advs.ndim) * delta,
                0, 1
            )

            # accept only if adversarial
            mask = is_adversarial(proposal)
            x_advs = ep.where(
                atleast_kd(mask, x_advs.ndim),
                proposal,
                x_advs
            )

            # -------------------------------------------------
            # Project back to boundary (KEY TSBA STEP)
            # -------------------------------------------------
            x_advs = self._binary_search(is_adversarial, originals, x_advs)

        return restore_type(x_advs)

    # =========================================================
    # Subspace sampling
    # =========================================================
    def _sample_subspace_noise(self, x):
        noise = ep.normal(x, x.shape)

        # flatten
        noise_flat = noise.reshape((noise.shape[0], -1))

        # select random subspace
        k = min(self.subspace_dim, noise_flat.shape[1])
        idx = np.random.choice(noise_flat.shape[1], k, replace=False)

        mask = np.zeros_like(noise_flat.numpy())
        mask[:, idx] = 1.0

        mask = ep.from_numpy(x, mask)
        noise_flat = noise_flat * mask

        return noise_flat.reshape(x.shape)

    # =========================================================
    # Orthogonal projection
    # =========================================================
    def _orthogonal_projection(self, delta, v):
        delta_flat = flatten(delta)
        v_flat = flatten(v)

        proj = ep.sum(delta_flat * v_flat, axis=-1) / (
            ep.sum(v_flat * v_flat, axis=-1) + 1e-12
        )

        return delta - atleast_kd(proj, delta.ndim) * v

    # =========================================================
    # Binary search to boundary
    # =========================================================
    def _binary_search(self, is_adv, originals, perturbed):
        d = int(np.prod(perturbed.shape[1:]))

        highs = ep.ones_like(self.distance(originals, perturbed))
        lows = ep.zeros_like(highs)

        thresholds = highs * self.gamma / (d * math.sqrt(d))

        while ep.any(highs - lows > thresholds):
            mids = (lows + highs) / 2
            mid_points = (1 - mids) * originals + mids * perturbed

            mask = is_adv(mid_points)
            highs = ep.where(mask, mids, highs)
            lows = ep.where(mask, lows, mids)

        return (1 - highs) * originals + highs * perturbed
