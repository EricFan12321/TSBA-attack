import math
import eagerpy as ep
import numpy as np
from typing import Union, Any, Optional
from typing_extensions import Literal


from foolbox.attacks import LinearSearchBlendedUniformNoiseAttack
from foolbox.tensorboard import TensorBoard
from foolbox.attacks.base import (
    MinimizationAttack,
    get_is_adversarial,
    get_criterion,
    raise_if_kwargs,
    verify_input_bounds,
    T,
)
from foolbox.distances import l2, linf
from foolbox.devutils import atleast_kd, flatten
from foolbox.models import Model
from foolbox.criteria import Criterion




class LineWalkerAttack(MinimizationAttack):
    """
    Decision-based adversarial attack that walks along
    the tangent space of the decision boundary.
    """

    def __init__(
        self,
        init_attack: Optional[MinimizationAttack] = None,
        steps: int = 64,
        boundary_estimation_steps: int = 20, # ↓ IMPORTANT: reduce from 100
        gamma: float = 1.0,
        stepsize_search: Literal["geometric_progression"] = "geometric_progression",
        constraint: Literal["l2", "linf"] = "l2",
        tensorboard: Union[Literal[False], None, str] = False,
        # alpha: float = 0.2,    # ← NEW: normal weight
        # beta: float = 1.0,     # ← NEW: tangent weight
        lambda_tangent: float = 5.0,   # ← NEW (ratio parameter)
    ):
        self.init_attack = init_attack
        self.steps = steps
        self.boundary_estimation_steps = boundary_estimation_steps
        self.gamma = gamma
        self.stepsize_search = stepsize_search
        self.constraint = constraint
        self.tensorboard = tensorboard
        self.lambda_tangent = lambda_tangent
        # self.alpha = alpha
        # self.beta = beta

        assert constraint in ("l2", "linf")
        self.distance = l2 if constraint == "l2" else linf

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
        verify_input_bounds(originals, model)

        criterion = get_criterion(criterion)
        is_adversarial = get_is_adversarial(criterion, model)

        # ---- initialization ----
        if starting_points is None:
            init_attack = (
                self.init_attack
                if self.init_attack is not None
                else LinearSearchBlendedUniformNoiseAttack(steps=50)
            )
            x_advs = init_attack.run(
                model, originals, criterion, early_stop=early_stop
            )
        else:
            x_advs = ep.astensor(starting_points)

        if not ep.all(is_adversarial(x_advs)):
            raise ValueError("Initialization failed: non-adversarial starting point.")
        tb = TensorBoard(logdir=self.tensorboard)

        # Project to boundary
        x_advs = self._binary_search(is_adversarial, originals, x_advs)
        distances = self.distance(originals, x_advs)

        for step in range(self.steps):
            delta = self.select_delta(originals, distances, step)

            # ---- estimate boundary normal ----
            normal = self._estimate_boundary_normal(
                is_adversarial,
                x_advs,
                delta,
                self.boundary_estimation_steps,
            )
            
            # ---- tangent projection ----
            d = x_advs - originals
            d_parallel = self._project_to_tangent(d, normal)

            # normalize components
            normal_unit = normal / (
                ep.norms.l2(atleast_kd(flatten(normal), normal.ndim)) + 1e-12
            )
            
            tangent_unit = d_parallel / (
                ep.norms.l2(atleast_kd(flatten(d_parallel), d_parallel.ndim)) + 1e-12
            )

            # ---- LineWalker update: normal + tangent ----
            # update = self.alpha*normal_unit + self.beta * tangent_unit 

            update = normal_unit + self.lambda_tangent * tangent_unit 
            update /= ep.norms.l2(atleast_kd(flatten(update), update.ndim)) + 1e-12
            if self.constraint == "linf":
                update = ep.sign(update)
                
            # if self.constraint == "linf":
            #     update = ep.sign(d_parallel)
            # else:
            #     update = d_parallel

            # ---- step size search ----
            if self.stepsize_search == "geometric_progression":
                epsilons = distances / math.sqrt(step + 1)
                while True:
                    proposals = ep.clip(
                        x_advs + atleast_kd(epsilons, x_advs.ndim) * update, 0, 1
                    )
                    success = is_adversarial(proposals)
                    epsilons = ep.where(success, epsilons, epsilons / 2.0)

                    if ep.all(success):
                        break
                        
                x_advs = ep.clip(
                    x_advs + atleast_kd(epsilons, x_advs.ndim) * update, 0, 1
                )
                assert ep.all(is_adversarial(x_advs))
                x_advs = self._binary_search(is_adversarial, originals, x_advs)  # Binary search to return to the boundary.
                assert ep.all(is_adversarial(x_advs))

            elif self.stepsize_search == "grid_search":
                eps_grid = ep.expand_dims(
                    ep.from_numpy(
                        distances,
                        np.logspace(-4, 0, num=20, endpoint=True, dtype=np.float32),
                    ),
                    1,
                ) * ep.expand_dims(distances, 0)

                proposals_list = []
                for eps in eps_grid:
                    proposals = x_advs + atleast_kd(eps, update.ndim) * update
                    proposals = ep.clip(proposals, 0, 1)
                    mask = is_adversarial(proposals)
                    proposals = self._binary_search(
                        is_adversarial, originals, proposals
                    )

                    # only use new values where initial guess was already adversarial
                    proposals = ep.where(
                        atleast_kd(mask, x_advs.ndim), proposals, x_advs
                    )

                    proposals_list.append(proposals)
                proposals = ep.stack(proposals_list, 0)
                proposals_distances = self.distance(
                    ep.expand_dims(originals, 0), proposals
                )
                minimal_idx = ep.argmin(proposals_distances, 0)
                x_advs = proposals[minimal_idx]

            distances = self.distance(originals, x_advs)
            tb.histogram("norms", distances, step)  # log distances change along steps

        return restore_type(x_advs)

    # def _estimate_boundary_normal(
    #     self,
    #     is_adversarial,
    #     x_advs: ep.Tensor,
    #     delta: ep.Tensor,
    #     steps: int,
    # ) -> ep.Tensor:

    #     noise_shape = tuple([steps] + list(x_advs.shape))
    #     if self.constraint == "l2":
    #         noise = ep.normal(x_advs, noise_shape)
    #     else:
    #         noise = ep.uniform(x_advs, -1, 1, noise_shape)

    #     noise /= atleast_kd(
    #         ep.norms.l2(flatten(noise), axis=-1) + 1e-12, noise.ndim
    #     )

    #     # perturbed = ep.expand_dims(x, 0) + atleast_kd(delta, noise.ndim) * noise       
    #     perturbed = x_advs + atleast_kd(delta, noise.ndim) * noise
    #     perturbed = ep.clip(perturbed, 0, 1)
    #     decisions = is_adversarial(perturbed)

    #     labels = ep.where(
    #         atleast_kd(decisions, noise.ndim),
    #         ep.ones_like(noise),
    #         -ep.ones_like(noise),
    #     )

    #     normal = ep.mean(labels * noise, axis=0)
    #     normal /= ep.norms.l2(flatten(normal), axis=-1) + 1e-12
    #     return normal
    def _estimate_boundary_normal(
        self,
        is_adversarial,
        x_advs: ep.Tensor,
        delta: ep.Tensor,
        steps: int,
    ) -> ep.Tensor:
        # (steps, bs, ...)
        noise_shape = tuple([steps] + list(x_advs.shape))
    
        if self.constraint == "l2":
            rv = ep.normal(x_advs, noise_shape)
        elif self.constraint == "linf":
            rv = ep.uniform(x_advs, low=-1, high=1, shape=noise_shape)
    
        # normalize random directions
        rv /= atleast_kd(
            ep.norms.l2(flatten(rv, keep=1), -1),
            rv.ndim,
        ) + 1e-12
    
        # scale noise
        scaled_rv = atleast_kd(ep.expand_dims(delta, 0), rv.ndim) * rv
    
        # generate neighbors
        perturbed = ep.expand_dims(x_advs, 0) + scaled_rv
        perturbed = ep.clip(perturbed, 0, 1)
    
        # ---- HSJA-style decision loop ----
        multipliers_list = []
        for step in range(steps):
            decision = is_adversarial(perturbed[step])  # (bs,)
            multipliers_list.append(
                ep.where(
                    decision,
                    ep.ones(x_advs, (len(x_advs),)),
                    -ep.ones(x_advs, (len(x_advs),)),
                )
            )
    
        # (steps, bs)
        multipliers = ep.stack(multipliers_list, 0)
    
        # estimate normal as sign-weighted average
        normal = ep.mean(
            atleast_kd(multipliers, rv.ndim) * rv,
            axis=0,
        )
    
        # normalize
        normal /= ep.norms.l2(
            atleast_kd(flatten(normal), normal.ndim)
        ) + 1e-12
    
        return normal

        
    def _project_to_tangent(self, d: ep.Tensor, normal: ep.Tensor) -> ep.Tensor:
        d_flat = flatten(d)
        n_flat = flatten(normal)

        proj = ep.sum(d_flat * n_flat, axis=-1) / (
            ep.sum(n_flat * n_flat, axis=-1) + 1e-12
        )

        return d - atleast_kd(proj, d.ndim) * normal


    def _binary_search(self, is_adv, originals, perturbed):
        d = int(np.prod(perturbed.shape[1:]))
        
        if self.constraint == "linf":
            highs = linf(originals, perturbed)
            thresholds = highs * self.gamma / (d * d)
        else:
            highs = ep.ones_like(linf(originals, perturbed))
            thresholds = highs * self.gamma / (d * math.sqrt(d))
            
        lows = ep.zeros_like(highs)

        while ep.any(highs - lows > thresholds):
            mids = (lows + highs) / 2
            mids_perturbed = (1 - mids) * originals + mids * perturbed
            mask = is_adv(mids_perturbed)
            highs = ep.where(mask, mids, highs)
            lows = ep.where(mask, lows, mids)
                
        return (1 - highs) * originals + highs * perturbed


    # Choose delta (same as HSJA)
    def select_delta(self, originals, distances, step):
        if step == 0:
            result = 0.1 * ep.ones_like(distances)
        else:
            d = int(np.prod(originals.shape[1:]))

            if self.constraint == "linf":
                theta = self.gamma / (d * d)
                result = d * theta * distances
            else:
                theta = self.gamma / (d * np.sqrt(d))
                result = np.sqrt(d) * theta * distances
        return result
        
    def distance(self, x):
        """
        Required by Foolbox MinimizationAttack interface.
        This distance is only used for bookkeeping and does not
        affect the attack logic.
        """
        # x is an EagerPy tensor
        return ep.norms.l2(x, axis=(1, 2, 3))

