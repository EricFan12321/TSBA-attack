import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from subspace import DCTSubspace


class DCTSubspaceTests(unittest.TestCase):
    def test_dimension_and_source_orthogonality(self):
        rng = np.random.default_rng(4)
        space = DCTSubspace(224, 224, low_h=56, low_w=56)
        source = rng.standard_normal((3, 224, 224))
        direction = space.sample_direction(rng, source)
        self.assertEqual(space.dimension, 9408)
        self.assertAlmostEqual(float(np.sum(direction * source)), 0.0, places=9)
        coeff = space.coefficients(direction)
        self.assertTrue(np.allclose(coeff[:, 56:, :], 0.0, atol=1e-10))
        self.assertTrue(np.allclose(coeff[:, :, 56:], 0.0, atol=1e-10))
        self.assertAlmostEqual(float(np.linalg.norm(direction.ravel())), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
