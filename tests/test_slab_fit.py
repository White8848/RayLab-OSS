"""透光平板测试。仅使用解析模型与合成数据，不代表实物标定。"""
import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from slab_fit import (predict, read_measurements, validate_measurements,
                      fit_slab, apply_fit, FitCancelled)


class SlabFitTests(unittest.TestCase):
    def test_no_data_or_invalid_measurement(self):
        for bad in ([], [[1., .9]], [[0., .9, .1]], [[.5, 0., .1]], [[1., 1.01, 0.]],
                    [[1., 90., 10.]], [[1., .9, -.1]], [[1., .9, math.nan]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                validate_measurements(bad)
        for bad in (dict(loading=0), dict(g=1), dict(ior=.5), dict(rays=10)):
            with self.assertRaises(ValueError):
                fit_slab([[1, .8, .1]], **bad)
        with self.assertRaises(FitCancelled):
            fit_slab([[1, .8, .1]], cancelled=lambda: True)

    def test_csv_percentages(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "试样数据.csv"
            path.write_text("厚度,透射率,离轴占比\n1,85,5.6\n2,75%,30%\n", encoding="utf-8-sig")
            np.testing.assert_allclose(read_measurements(path), [[1, .85, .056], [2, .75, .30]])
            path.write_text("1,5,0,7\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_measurements(path)

    def test_no_scattering_obeys_beer_lambert(self):
        for thickness in (.5, 1., 3.7):
            p = predict(thickness, 0., .27, ior=1., rays=8192)
            expected = math.exp(-.27 * thickness)
            self.assertAlmostEqual(p["transmission"], expected, places=10)
            self.assertAlmostEqual(p["absorbed"], 1.-expected, places=10)
            self.assertEqual(p["off_axis"], 0)
            self.assertEqual(p["escaped"] + p["truncated"], 0)

    def test_plane_parallel_fresnel_series(self):
        index = 1.58
        r = ((index-1) / (index+1))**2
        a = math.exp(-.05 * 1.7)
        p = predict(1.7, 0., .05, ior=index, rays=120_000)
        expected = (1-r)**2 * a/(1-(r*a)**2)
        self.assertAlmostEqual(p["transmission"], expected, delta=.004)
        self.assertAlmostEqual(p["escaped"], r + r*a*expected, delta=.004)
        self.assertEqual(p["off_axis"], 0)

    def test_single_thickness_fit(self):
        synthetic = predict(1., 2., .04, ior=1.52, g=.75, seed=8317, rays=150_000)
        result = fit_slab([[1., synthetic["transmission"], synthetic["off_axis"]]],
                          ior=1.52, g=.75, rays=65536)
        self.assertAlmostEqual(result["mu_s"], 2., delta=.1)
        self.assertAlmostEqual(result["mu_a"], .04, delta=.005)
        self.assertTrue(result["warnings"])
        self.assertLess(result["rmse"], .01)

    def test_multiple_thickness_and_loading(self):
        # 实际 μs=3/mm，样片 6‰ 对应的 3‰ 参考值为 1.5/mm。
        rows = []
        for thickness in (.5, 1., 1.8):
            p = predict(thickness, 3., .02, ior=1.52, g=.75, seed=8317, rays=150_000)
            rows.append([thickness, p["transmission"], p["off_axis"]])
        steps = []
        result = fit_slab(rows, ior=1.52, g=.75, loading=6., progress=lambda i, msg: steps.append(i))
        self.assertEqual(steps[-1], 9)
        self.assertLess(result["rmse"], .01)
        self.assertLess(result["max_unresolved"], .001)
        self.assertAlmostEqual(result["mu_s"], 1.5, delta=.05)
        self.assertAlmostEqual(result["mu_s_effective"], 3., delta=.1)
        self.assertAlmostEqual(result["mu_a"], .02, delta=.004)
        self.assertEqual(len(result["predictions"]), len(rows))
        original = dict(kind="glass", loading=2., spectral={"G": {"mu_s": 1.}}, roughness=2.)
        before = copy.deepcopy(original)
        applied = apply_fit(original, result)
        self.assertEqual(original, before)
        self.assertEqual(applied["loading"], 2.)
        self.assertEqual(applied["spectral"], before["spectral"])
        self.assertEqual(applied["roughness"], 2.)
        self.assertIsNot(applied["spectral"], original["spectral"])
        with self.assertRaises(ValueError):
            apply_fit({"kind": "opaque"}, result)


if __name__ == "__main__":
    unittest.main()
