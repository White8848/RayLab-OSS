"""Independent geometric checks for TIR and large launches."""
import os
import unittest
import numpy as np
from engine import simulate


class GuidingTests(unittest.TestCase):
    def test_internal_reflection(self):
        # Incidence on the column side is > 65 degrees (critical angle 41.8
        # degrees). All rays that strike the side from within must turn inward.
        result = simulate(dict(backend=os.getenv('RAYLAB_TEST_BACKEND','cpu'),
                               rays=128, mode='glass', angle=35, ior=1.5, r0=4,
                               z0=1, length=60, source_radius=0, max_bounces=32,
                               absorption=0, height=80, width=200))
        hits = 0
        for path in result['paths']:
            xyz = path[np.isfinite(path).all(axis=1)]
            for prev, point, following in zip(xyz, xyz[1:], xyz[2:]):
                if 1.001 < point[2] < 60.999:
                    hits += 1
                    self.assertGreater(np.dot(point[:2]-prev[:2], point[:2]),0)
                    self.assertLess(np.dot(following[:2]-point[:2], point[:2]),0)
                    self.assertLessEqual(np.linalg.norm(following[:2]),4.0001)
        self.assertGreater(hits, 100)
        self.assertEqual(result['absorbed'],0)

    def test_multi_batch(self):
        # Cross the 2**20 dispatch boundary and exercise a partial final block.
        cfg = dict(mode='free',rays=1_100_007,pixels=47,seed=125,source_radius=0.25)
        actual = simulate(dict(cfg, backend=os.getenv('RAYLAB_TEST_BACKEND','cpu')))
        base = simulate(dict(cfg, backend='cpu'))
        np.testing.assert_allclose(actual['grid'],base['grid'],rtol=1e-10)
        np.testing.assert_allclose(actual['paths'],base['paths'],atol=1e-5,equal_nan=True)
