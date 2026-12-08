import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from initialization import find_initial_adversarial
from query_oracle import CountingOracle
from subspace import DCTSubspace
from tsba import TSBAParams, project_to_boundary, rmse, run_tsba


def _linear_problem(seed=0):
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((10, 3 * 32 * 32))

    def predict(image):
        return int(np.argmax(weights @ np.asarray(image, dtype=np.float64).ravel()))

    clean = rng.random((3, 32, 32))
    label = predict(clean)
    init = find_initial_adversarial(clean, label, predict, seed=seed,
                                    initial_sigma=1.0, max_attempts=12)
    return predict, clean, label, init


class SubspaceRatioTests(unittest.TestCase):
    def test_ratio_matches_imagenet_and_cifar_blocks(self):
        self.assertEqual(DCTSubspace.from_ratio(224, 224, ratio=0.25).low_h, 56)
        cifar = DCTSubspace.from_ratio(32, 32, ratio=0.25)
        self.assertEqual((cifar.low_h, cifar.low_w, cifar.dimension), (8, 8, 192))

    def test_invalid_ratio_rejected(self):
        with self.assertRaises(ValueError):
            DCTSubspace.from_ratio(32, 32, ratio=0.0)


class BoundarySearchOptionTests(unittest.TestCase):
    def test_unverified_search_skips_endpoint_queries(self):
        calls = []

        def oracle(image):
            calls.append(1)
            return int(float(np.mean(image)) > 0.5)

        clean, adversarial = np.zeros((1, 2, 2)), np.ones((1, 2, 2))
        verified = project_to_boundary(clean, adversarial, 0, oracle, 0.01)
        n_verified = len(calls)
        calls.clear()
        unverified = project_to_boundary(clean, adversarial, 0, oracle, 0.01,
                                         verify_endpoints=False)
        self.assertEqual(n_verified - len(calls), 2)
        np.testing.assert_allclose(verified, unverified)

    def test_low_bracket_saves_queries(self):
        calls = []

        def oracle(image):
            calls.append(1)
            return int(float(np.mean(image)) > 0.95)

        clean, adversarial = np.zeros((1, 2, 2)), np.ones((1, 2, 2))
        project_to_boundary(clean, adversarial, 0, oracle, 0.001, verify_endpoints=False)
        full = len(calls)
        calls.clear()
        result = project_to_boundary(clean, adversarial, 0, oracle, 0.001,
                                     verify_endpoints=False, low=0.9)
        self.assertLess(len(calls), full)
        self.assertGreater(float(np.mean(result)), 0.95)


class TSBATests(unittest.TestCase):
    def test_defaults_match_frozen_imagenet_calibration(self):
        p = TSBAParams()
        self.assertEqual((p.step_fraction, p.estimation_samples, p.estimation_probe_fraction,
                          p.max_invalid_candidate_retries, p.relative_tolerance,
                          p.warm_start_margin, p.max_failed_rounds, p.max_iterations),
                         (0.6, 20, 0.05, 8, 0.01, 0.1, 3, 10000))
        self.assertEqual(TSBAParams.tsba_e(), p)

    def test_params_validation(self):
        with self.assertRaises(ValueError):
            TSBAParams(step_fraction=0.0)
        with self.assertRaises(ValueError):
            TSBAParams(estimation_samples=1)
        with self.assertRaises(ValueError):
            TSBAParams(projection="sometimes")

    def test_run_respects_budget_and_stays_adversarial(self):
        predict, clean, label, init = _linear_problem()
        oracle = CountingOracle(predict, budget=300,
                                initialization_evaluations=init.base_evaluations)
        result = run_tsba(clean, init.adversarial, label, oracle,
                          DCTSubspace.from_ratio(32, 32, ratio=0.25),
                          TSBAParams(), seed=0)
        self.assertLessEqual(result["total_base_evaluations"], 300)
        self.assertEqual(result["total_base_evaluations"],
                         oracle.counts.base_model_evaluations)
        self.assertNotEqual(predict(result["adversarial"]), label)
        self.assertLess(result["final_rmse"], rmse(init.adversarial, clean))
        self.assertIn(result["stop_reason"],
                      {"query_budget", "iteration_limit", "retry_exhausted"})
        adversarial = result["adversarial"]
        self.assertTrue(adversarial.min() >= 0.0 and adversarial.max() <= 1.0)

    def test_estimated_direction_run_counts_probes_and_respects_budget(self):
        predict, clean, label, init = _linear_problem(seed=1)
        oracle = CountingOracle(predict, budget=300,
                                initialization_evaluations=init.base_evaluations)
        result = run_tsba(clean, init.adversarial, label, oracle,
                          DCTSubspace.from_ratio(32, 32, ratio=0.25),
                          TSBAParams.tsba_e(), seed=0)
        self.assertGreater(result["estimation_base_evaluations"], 0)
        self.assertLessEqual(result["estimation_base_evaluations"],
                             result["attack_base_evaluations"])
        self.assertEqual(result["total_base_evaluations"],
                         oracle.counts.base_model_evaluations)
        self.assertLessEqual(result["total_base_evaluations"], 300)
        self.assertNotEqual(predict(result["adversarial"]), label)
        self.assertLess(result["final_rmse"], rmse(init.adversarial, clean))

    def test_removed_variant_options_rejected(self):
        for removed in ({"direction_mode": "random"}, {"binary_search_tolerance_rmse": 0.005},
                        {"step_adaptation": 1.5}):
            with self.assertRaises(TypeError):
                TSBAParams(**removed)


if __name__ == "__main__":
    unittest.main()
