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


class IBTA(MinimizationAttack):
    """
    Interior Boundary Tangent Attack (IBTA)
    """

    def __init__(
        self,
        init_attack: Optional[MinimizationAttack] = None,
        steps: int = 120,
        initial_normal_eval_steps: int = 100,
        max_normal_eval_steps: int = 10000,
        stepsize_search: Literal["geometric_progression"] = "geometric_progression",
        gamma: float = 1.0,
        tensorboard: Union[Literal[False], None, str] = False,
        constraint: Literal["l2", "linf"] = "l2",
        # angle_threshold: float = 1e-3, 
        tangent_threshold: float = 1e-2,        
    ):
        self.init_attack = init_attack
        self.steps = steps
        self.initial_num_evals = initial_normal_eval_steps
        self.max_num_evals = max_normal_eval_steps
        self.stepsize_search = stepsize_search
        self.gamma = gamma
        self.tensorboard = tensorboard
        self.constraint = constraint
        # self.angle_threshold = angle_threshold   # ★ NEW
        self.tangent_threshold = tangent_threshold
        assert constraint in ("l2", "linf")
        self.distance = l2 if constraint == "l2" else linf

    # ============================================================
    # Main attack loop
    # ============================================================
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

        # ---- initialization ----
        if starting_points is None:
            init_attack = (
                self.init_attack
                if self.init_attack is not None
                else LinearSearchBlendedUniformNoiseAttack(steps=50)
            )
            x_adv = init_attack.run(
                model, originals, criterion, early_stop=early_stop
            )
        else:
            x_adv = ep.astensor(starting_points)

        if not ep.all(is_adversarial(x_adv)):
            raise ValueError("Initialization failed.")

        tb = TensorBoard(logdir=self.tensorboard)
        distances = self.distance(originals, x_adv)

        # ============================================================
        # IBTA iterations
        # ============================================================
        for step in range(self.steps):
            delta = self.select_delta(originals, distances, step)

            boundary_estimation_steps = int(
                min(self.initial_num_evals * math.sqrt(step + 1), self.max_num_evals)
            )

            # ---- boundary anchor (read-only) ----
            x_b = self._binary_search(is_adversarial, originals, x_adv)

            # ---- normal estimation at boundary ----
            normal = self._estimate_boundary_normal(
                is_adversarial,
                x_b,
                delta,
                boundary_estimation_steps,
            )

            # ---- tangent direction ----
            # d = x_adv - originals
            d = originals - x_adv 
            d_tangent = self._project_to_tangent(d, normal)

            tangent_norm = ep.norms.l2(
                atleast_kd(flatten(d_tangent), d_tangent.ndim)
            ) + 1e-12
            tangent_unit = d_tangent / tangent_norm

            # # ====================================================
            # # ★ Angle-alignment termination
            # # ====================================================
            # d_flat = flatten(d)
            # t_flat = flatten(tangent_unit)

            # cos_theta = ep.sum(d_flat * t_flat, axis=-1) / (
            #     ep.norms.l2(d_flat, axis=-1) + 1e-12
            # )

            # if ep.all(ep.abs(cos_theta) < self.angle_threshold):
            #     break
            # ====================================================
            # ★ Tangent norm termination (NEW)
            # ====================================================
            # ====================================================
            if tangent_norm < self.tangent_threshold:
                break

            update = tangent_unit
            if self.constraint == "linf":
                update = ep.sign(update)

            # ---- step-size search ----
            epsilons = distances / math.sqrt(step + 1)

            while True:
                proposals = ep.clip(
                    x_adv + atleast_kd(epsilons, x_adv.ndim) * update,
                    0,
                    1,
                )
                success = is_adversarial(proposals)
                epsilons = ep.where(success, epsilons, epsilons / 2.0)

                if ep.all(success):
                    break

            x_adv = ep.clip(
                x_adv + atleast_kd(epsilons, x_adv.ndim) * update,
                0,
                1,
            )
            assert ep.all(is_adversarial(x_adv))

            distances = self.distance(originals, x_adv)
            tb.histogram("norms", distances, step)

        # ---- final boundary-tight output ----
        x_final = self._binary_search(is_adversarial, originals, x_adv)
        return restore_type(x_final)

    # ============================================================
    # Boundary normal estimation (unchanged)
    # ============================================================
    def _estimate_boundary_normal(
        self,
        is_adversarial,
        x_b: ep.Tensor,
        delta: ep.Tensor,
        steps: int,
    ) -> ep.Tensor:
        noise_shape = tuple([steps] + list(x_b.shape))

        if self.constraint == "l2":
            rv = ep.normal(x_b, noise_shape)
        else:
            rv = ep.uniform(x_b, low=-1, high=1, shape=noise_shape)

        rv /= atleast_kd(
            ep.norms.l2(flatten(rv, keep=1), -1),
            rv.ndim,
        ) + 1e-12

        perturbed = ep.expand_dims(x_b, 0) + atleast_kd(
            ep.expand_dims(delta, 0), rv.ndim
        ) * rv
        perturbed = ep.clip(perturbed, 0, 1)

        multipliers = []
        for i in range(steps):
            decision = is_adversarial(perturbed[i])
            multipliers.append(
                ep.where(
                    decision,
                    ep.ones(x_b, (len(x_b),)),
                    -ep.ones(x_b, (len(x_b),)),
                )
            )

        multipliers = ep.stack(multipliers, 0)
        normal = ep.mean(atleast_kd(multipliers, rv.ndim) * rv, axis=0)

        normal /= ep.norms.l2(
            atleast_kd(flatten(normal), normal.ndim)
        ) + 1e-12
        return normal

    def _project_to_tangent(self, d: ep.Tensor, normal: ep.Tensor) -> ep.Tensor:
        d_flat = flatten(d)
        normal = -normal
        n_flat = flatten(normal)

        proj = ep.sum(d_flat * n_flat, axis=-1)       
        # / (
        #     ep.sum(n_flat * n_flat, axis=-1) + 1e-12
        # )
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

    def select_delta(self, originals, distances, step):
        if step == 0:
            return 0.1 * ep.ones_like(distances)

        d = int(np.prod(originals.shape[1:]))

        if self.constraint == "linf":
            theta = self.gamma / (d * d)
            return d * theta * distances
        else:
            theta = self.gamma / (d * np.sqrt(d))
            return np.sqrt(d) * theta * distances
    
    def distance(self, originals: ep.Tensor, perturbed: ep.Tensor) -> ep.Tensor:
        """
        Required by Foolbox MinimizationAttack interface.
        Used only for logging / step-size heuristics.
        """
        if self.constraint == "linf":
            return linf(originals, perturbed)
        else:
            return l2(originals, perturbed)

