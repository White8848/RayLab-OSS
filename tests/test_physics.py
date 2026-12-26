"""独立物理基准。默认 CPU，设置 RAYLAB_TEST_BACKEND=optix 或 cuda 可测 GPU。"""
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from engine import simulate


BACKEND = os.environ.get("RAYLAB_TEST_BACKEND", "cpu")
BUDGET = ("captured", "escaped", "absorbed", "truncated")


def _square_fraction(half_side, height):
    """朗伯点源照射同轴正方形，积分 h²/[π(h²+x²+y²)²] 得到的通量比。"""
    t = half_side / math.hypot(half_side, height)
    return 4 * t * math.atan(t) / math.pi


def _plate_stl(x_min):
    """z=10 的双面平镜，x_min=0 时遮住 +X 半边。两片法线故意相反。"""
    a, b, c, d = (x_min, -100), (100, -100), (100, 100), (x_min, 100)
    lines = ["solid mirror"]
    for normal, face in ((1, (a, b, c)), (-1, (a, d, c))):
        lines.extend([f"facet normal 0 0 {normal}", "outer loop"])
        lines.extend(f"vertex {x} {y} 10" for x, y in face)
        lines.extend(["endloop", "endfacet"])
    lines.append("endsolid mirror")
    return "\n".join(lines)


class PhysicsTests(unittest.TestCase):
    def _simulate(self, **params):
        cfg = dict(backend=BACKEND, flux=73.0, seed=291, source_radius=0.0,
                   height=100.0, width=200.0, pixels=18, rays=4096, max_bounces=6)
        cfg.update(params)
        result = simulate(cfg)
        grid, paths = result["grid"], result["paths"]
        self.assertEqual(grid.shape, (cfg["pixels"], cfg["pixels"]))
        self.assertTrue(np.isfinite(grid).all() and np.all(grid >= 0))
        budget = [result[key] for key in BUDGET]
        self.assertTrue(all(math.isfinite(v) and v >= 0 for v in budget))
        self.assertAlmostEqual(math.fsum(budget), cfg["flux"], delta=1e-7)
        # lux × m² 必须还原为接收光通量 lm。
        area = (cfg["width"] * 1e-3 / cfg["pixels"]) ** 2
        self.assertAlmostEqual(grid.sum(dtype=np.float64) * area, result["captured"], delta=1e-7)
        self.assertEqual(paths.shape, (min(128, cfg["rays"]), cfg["max_bounces"] + 2, 3))
        valid = np.isfinite(paths).all(axis=2)
        self.assertTrue(valid[:, :2].all())
        self.assertTrue(np.isnan(paths[~valid]).all())
        self.assertFalse(np.any(~valid[:, :-1] & valid[:, 1:]))
        np.testing.assert_array_equal(paths[:, 0, 2], 0)
        return result

    def test_lambertian_finite_square(self):
        n, flux, width, h = 140_000, 123.5, 240.0, 120.0
        res = self._simulate(mode="free", angle=90, rays=n, flux=flux, height=h, width=width)
        self.assertEqual(res["absorbed"] + res["truncated"], 0)
        self.assertTrue(np.isnan(res["paths"][:, 2:]).all())
        # 外部全屏和中央 6×6 像素分别检验总量和分布。允许五倍二项标准误差。
        center = res["grid"][6:12, 6:12].sum() * (width * 1e-3 / 18) ** 2
        for half_side, captured in ((width / 2, res["captured"]), (width / 6, center)):
            p = _square_fraction(half_side, h)
            self.assertAlmostEqual(captured / flux, p, delta=5 * math.sqrt(p * (1 - p) / n))

    def test_paths_agree_with_yx_histogram(self):
        # 全部光线都有轨迹可查，圆形光源和 27° 锥内光线均落在接收面。
        n, pixels, flux = 97, 16, 31.5
        res = self._simulate(mode="free", rays=n, pixels=pixels, angle=27,
                             source_radius=2.0, width=160, flux=flux)
        self.assertAlmostEqual(res["captured"], flux)
        start, end = res["paths"][:, 0], res["paths"][:, 1]
        self.assertTrue(np.all(np.linalg.norm(start[:, :2], axis=1) <= 2.00001))
        np.testing.assert_allclose(end[:, 2], 100, atol=1e-5)
        counts, _, _ = np.histogram2d(end[:, 1], end[:, 0], bins=pixels, range=[[-80, 80]] * 2)
        np.testing.assert_allclose(res["grid"], counts * (flux / n) / 0.01**2, rtol=1e-7)

    def test_stl_absorption_reflection_and_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mirror.stl"
            path.write_text(_plate_stl(-100), encoding="ascii")
            settings = dict(mode="stl", stl_path=str(path), angle=30)
            # 反弹上限为零时，遇到镜面立即截断，尚未发生吸收。
            for depth, rho, expected in ((0, 0, [0, 0, 0, 1]),
                                         (2, 0, [0, 0, 1, 0]),
                                         (2, 0.6, [0, 0.6, 0.4, 0])):
                with self.subTest(depth=depth, reflectivity=rho):
                    res = self._simulate(**settings, max_bounces=depth, reflectivity=rho)
                    np.testing.assert_allclose([res[key] / 73 for key in BUDGET], expected, atol=1e-8)
                    np.testing.assert_allclose(res["paths"][:, 1, 2], 10, atol=1e-5)
                    if rho:
                        # 平镜在 z=10，反射到 z=0 后横向位移恰为入射点横向坐标的两倍。
                        np.testing.assert_allclose(res["paths"][:, 2, 2], 0, atol=1e-5)
                        np.testing.assert_allclose(res["paths"][:, 2, :2],
                                                   2 * res["paths"][:, 1, :2], atol=1e-5)
            path.write_text(_plate_stl(0), encoding="ascii")
            half = self._simulate(**settings, reflectivity=0)
            self.assertAlmostEqual(half["captured"] / 73, 0.5, delta=0.04)
            self.assertEqual(half["grid"][:, 9:].sum(), 0)

    def test_glass_beer_lambert_along_oblique_paths(self):
        # 折射率匹配时无反射。由每条光线的几何长度独立求实际吸收。
        alpha, flux = 0.045, 82.0
        res = self._simulate(mode="glass", angle=32, rays=128, r0=30, z0=5,
                             length=25, ior=1, absorption=alpha, flux=flux)
        p = res["paths"].astype(np.float64)
        np.testing.assert_allclose(p[:, :4, 2], np.tile([0, 5, 30, 100], (128, 1)), atol=1e-4)
        expected = np.exp(-alpha * 25 * np.linalg.norm(p[:, 3], axis=1) / 100).mean()
        self.assertAlmostEqual(res["captured"] / flux, expected, delta=2e-6)
        self.assertAlmostEqual(res["absorbed"] / flux, 1 - expected, delta=2e-6)
        self.assertEqual(res["escaped"] + res["truncated"], 0)

    def test_glass_fresnel_multiple_internal_reflections(self):
        # 近轴、大口径下玻璃柱等效于平行平板。选 n=3 让内反射级数的贡献可测。
        n, flux, ior, length = 120_000, 96.0, 3.0, 12.0
        r = ((ior - 1) / (ior + 1)) ** 2
        for alpha in (0.0, 0.025):
            with self.subTest(absorption=alpha):
                res = self._simulate(mode="glass", rays=n, angle=0.1, length=length,
                                     r0=20, z0=8, max_bounces=18, flux=flux, ior=ior, absorption=alpha)
                a = math.exp(-alpha * length)
                # 每次完整往返增加 (r a)²，前后方向分别对所有出射阶次求和。
                forward = (1 - r) ** 2 * a / (1 - (r * a) ** 2)
                backward = r + r * a * forward
                for key, val in (("captured", forward), ("escaped", backward),
                                 ("absorbed", 1 - forward - backward)):
                    self.assertAlmostEqual(res[key] / flux, val, delta=5 * 0.5 / math.sqrt(n))
                self.assertLess(res["truncated"] / flux, 1e-4)


if __name__ == "__main__":
    unittest.main()
