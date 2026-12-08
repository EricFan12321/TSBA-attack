import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines import (GeoDAParams, QEBAParams, SurFreeParams, TriangleParams,
                       _geoda_query_schedule, _zigzag_mask, run_geoda, run_qeba,
                       run_surfree, run_triangle)
from initialization import find_initial_adversarial
from query_oracle import CountingOracle


def _problem(seed=0):
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((10, 3 * 32 * 32))

    def predict(image):
        return int(np.argmax(weights @ np.asarray(image, dtype=np.float64).ravel()))

    clean = rng.random((3, 32, 32))
    label = predict(clean)
    init = find_initial_adversarial(clean, label, predict, seed=seed,
                                    initial_sigma=1.0, max_attempts=12)
    return predict, clean, label, init


ATTACKS = {
    "qeba_f": lambda *a: run_qeba(*a[:4], QEBAParams(subspace="dct"), a[4]),
    "qeba_s": lambda *a: run_qeba(*a[:4], QEBAParams(subspace="resize"), a[4]),
    "geoda": lambda *a: run_geoda(*a[:4], GeoDAParams(), a[4]),
    "surfree": lambda *a: run_surfree(*a[:4], SurFreeParams(), a[4]),
    "triangle": lambda *a: run_triangle(*a[:4], TriangleParams(), a[4]),
}


class SubspaceBaselineTests(unittest.TestCase):
    def test_each_attack_respects_budget_and_returns_confirmed_adversarial(self):
        predict, clean, label, init = _problem()
        start_rmse = float(np.sqrt(np.mean((init.adversarial - clean) ** 2)))
        for name, attack in ATTACKS.items():
            with self.subTest(attack=name):
                oracle = CountingOracle(predict, budget=400,
                                        initialization_evaluations=init.base_evaluations)
                result = attack(clean, init.adversarial, label, oracle, 0)
                adversarial = np.asarray(result["adversarial"])
                self.assertNotEqual(predict(adversarial), label)
                self.assertLessEqual(result["total_base_evaluations"], 400)
                self.assertEqual(result["total_base_evaluations"],
                                 oracle.counts.base_model_evaluations)
                self.assertGreaterEqual(adversarial.min(), 0.0)
                self.assertLessEqual(adversarial.max(), 1.0)
                self.assertLess(result["final_rmse"], start_rmse)
                curve = [p["rmse"] for p in result["query_curve"]]
                self.assertEqual(curve, sorted(curve, reverse=True))

    def test_geoda_schedule_matches_official_recipe(self):
        schedule = _geoda_query_schedule(1000, 2, 0.6)
        self.assertEqual(schedule, [77, 108, 152, 213, 300])
        self.assertTrue(all(b > a for a, b in zip(schedule, schedule[1:])))

    def test_zigzag_mask_keeps_requested_share(self):
        mask = _zigzag_mask(32, 32, (0.0, 0.5))
        self.assertEqual(int(mask.sum()), 512)
        self.assertEqual(mask[0, 0], 1)
        self.assertEqual(mask[-1, -1], 0)


if __name__ == "__main__":
    unittest.main()
