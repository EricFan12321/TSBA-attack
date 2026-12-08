import unittest
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from query_oracle import CountingOracle, DynamicBatchPredictor, QueryBudgetExceeded
from metrics import l2_from_rmse, l2_distance, rmse
from tsba import project_to_boundary
import numpy as np


class QueryOracleTests(unittest.TestCase):
    def test_counts_initialization_and_smoothing_forwards(self):
        oracle = CountingOracle(lambda x: int(x[0]), budget=11,
                                evaluations_per_call=5,
                                initialization_evaluations=1)
        self.assertEqual(oracle([1]), 1)
        self.assertEqual(oracle.counts.oracle_calls, 1)
        self.assertEqual(oracle.counts.base_model_evaluations, 6)
        self.assertEqual(oracle.counts.initialization_evaluations, 1)

    def test_budget_is_reserved_before_query(self):
        oracle = CountingOracle(lambda x: 0, budget=3, evaluations_per_call=2)
        oracle([0])
        with self.assertRaises(QueryBudgetExceeded):
            oracle([0])

    def test_inference_failure_remains_charged(self):
        def fail(_):
            raise RuntimeError("model failure")
        oracle = CountingOracle(fail, budget=3)
        with self.assertRaises(RuntimeError):
            oracle([0])
        self.assertEqual(oracle.counts.base_model_evaluations, 1)
        self.assertEqual(oracle.counts.oracle_calls, 1)

    def test_dynamic_batch_predictor_returns_each_label(self):
        batcher = DynamicBatchPredictor(lambda xs: [int(np.mean(x) > 0.5) for x in xs],
                                        max_batch_size=8, max_wait_ms=20)
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                outputs = list(pool.map(batcher, [np.full((1,), i / 7) for i in range(8)]))
            self.assertEqual(outputs, [0, 0, 0, 0, 1, 1, 1, 1])
        finally:
            batcher.close()


class MetricTests(unittest.TestCase):
    def test_rmse_and_l2_conversion(self):
        x = np.zeros((3, 32, 32), dtype=np.float32)
        y = np.full_like(x, 0.05)
        self.assertAlmostEqual(rmse(x, y), 0.05, places=6)
        self.assertAlmostEqual(l2_distance(x, y), l2_from_rmse(0.05, x.size), places=5)


class BoundarySearchTests(unittest.TestCase):
    def test_valid_bracket_projects_to_requested_tolerance(self):
        clean = np.zeros((1, 1, 1), dtype=np.float64)
        adversarial = np.ones_like(clean)
        oracle = CountingOracle(lambda x: int(float(np.mean(x)) > 0.5), budget=30)
        result = project_to_boundary(clean, adversarial, 0, oracle, 1e-3)
        self.assertGreater(float(np.mean(result)), 0.5)
        self.assertLessEqual(oracle.counts.base_model_evaluations, 30)

    def test_invalid_bracket_is_rejected(self):
        clean = np.zeros((1, 1, 1), dtype=np.float64)
        candidate = np.full_like(clean, 0.25)
        oracle = CountingOracle(lambda x: 0, budget=10)
        with self.assertRaises(ValueError):
            project_to_boundary(clean, candidate, 0, oracle, 1e-3)


if __name__ == "__main__":
    unittest.main()
