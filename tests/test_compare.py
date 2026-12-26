"""合成亮度场验证，不含任何实测或 LightTools 对照数据。"""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compare_maps import compare, main


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.csv = root / "合成.csv"
        self.npz = root / "model.npz"
        self.q = np.linspace(-10, 10, 41)
        centers = (np.arange(100) + .5) / 5 - 10
        self.x, self.z = np.meshgrid(centers, centers)
        self.mask = np.ones((100, 100), dtype=bool)

    def _csv(self, xs, zs, fn):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Z/X"] + list(xs))
            for z in zs:
                writer.writerow([z] + [fn(x, z) for x in xs])

    def _model(self, image):
        np.savez(self.npz, luminance=np.broadcast_to(image, self.mask.shape), roi_mask=self.mask)

    def test_constant_offset_and_png(self):
        self._csv(self.q, self.q, lambda x, z: 120.)
        self._model(90.)
        summary, delta = compare(self.csv, self.npz)
        errors = summary["errors"]
        np.testing.assert_allclose(delta, -30.)
        self.assertAlmostEqual(errors["mae_cd_m2"], 30.)
        self.assertAlmostEqual(errors["rmse_cd_m2"], 30.)
        self.assertAlmostEqual(errors["relative_mean_error_pct"], -25.)
        self.assertAlmostEqual(errors["relative_mae_pct"], 25.)
        self.assertAlmostEqual(errors["normalized_shape_rmse"], 0.)
        self.assertEqual(summary["retained_tiles"], 400)
        self.assertEqual(summary["reference"]["p10_over_p90"], 1)
        out = self.csv.parent / "diff"
        with redirect_stdout(StringIO()):
            main([str(self.csv), "--prediction", str(self.npz), "--out", str(out)])
        self.assertEqual(json.loads(out.with_suffix(".json").read_text("utf-8")), summary)
        self.assertEqual(out.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_linear_interpolation_and_coordinate_order(self):
        def linear(x, z):
            return 100 + 2 * x - 4 * z
        self._model(linear(self.x, self.z))
        # 非均匀 X 间距及独立的 X、Z 升降序。
        qx = self.q + .06 * np.sin(np.pi * self.q)
        qz = np.linspace(-10., 10., 61)
        for x in (qx, qx[::-1]):
            for z in (qz, qz[::-1]):
                self._csv(x, z, linear)
                summary, delta = compare(self.csv, self.npz)
                np.testing.assert_allclose(delta, 0., atol=1e-11)
                p10, p90 = np.percentile(linear(self.x, self.z).reshape(20, 5, 20, 5).mean((1, 3)), [10, 90])
                self.assertAlmostEqual(summary["prediction"]["p10_over_p90"], p10 / p90)
                self.assertAlmostEqual(summary["errors"]["rmse_cd_m2"], 0., places=10)

    def test_no_auto_mirror(self):
        self._model(100 + 2 * self.x)
        self._csv(self.q, self.q, lambda x, z: 100 - 2*x)
        summary, delta = compare(self.csv, self.npz)
        expected = np.tile((np.arange(20) - 9.5) * 4, (20, 1))
        np.testing.assert_allclose(delta, expected)
        self.assertAlmostEqual(summary["errors"]["normalized_shape_rmse"], np.sqrt((expected**2).mean())/100)

    def test_roi_only_and_zero_reference(self):
        self.mask[:] = np.hypot(self.x, self.z) < 7.
        self._model(np.where(self.mask, 3., 1000.))
        self._csv(self.q[5:-5], self.q[5:-5], lambda x, z: 0.)
        summary, delta = compare(self.csv, self.npz)
        self.assertTrue(np.isnan(delta[0, 0]))
        self.assertEqual(summary["prediction"]["mean_cd_m2"], 3.)
        self.assertIsNone(summary["errors"]["relative_mean_error_pct"])
        self.assertIsNone(summary["errors"]["normalized_shape_rmse"])
        self.assertIsNone(summary["reference"]["p10_over_p90"])
        json.dumps(summary, allow_nan=False)

    def test_reject_missing_coverage_repeated_axes_and_bad_values(self):
        self._model(2.)
        for coords in (self.q[1:], self.q * .001, [0, 0, 10], [-10, 2, 1, 10]):
            self._csv(coords, self.q, lambda x, z: 2.)
            with self.assertRaises(ValueError):
                compare(self.csv, self.npz)
        for bad in (-1, np.nan, np.inf, ""):
            self._csv(self.q, self.q, lambda x, z: bad)
            with self.assertRaises(ValueError):
                compare(self.csv, self.npz)

    def test_reject_wrong_quantity_and_geometry(self):
        self._csv(self.q, self.q, lambda x, z: 2.)
        np.savez(self.npz, grid=self.x + 20, roi_mask=self.mask)
        with self.assertRaises(ValueError):
            compare(self.csv, self.npz)
        self._model(2.)
        self.npz.with_suffix(".json").write_text('{"width": 10}', encoding="utf-8")
        with self.assertRaises(ValueError):
            compare(self.csv, self.npz)


if __name__ == "__main__":
    unittest.main()
