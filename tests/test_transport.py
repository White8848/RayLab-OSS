"""工程模式的独立光学基准。可通过 RAYLAB_TEST_ASSEMBLY_BACKEND 指定待测后端。"""
import math
import unittest
import os

import numpy as np

from assembly import material, simulate


def _box(name, lo, hi):
    """封闭长方体，按外法线绕序，每面两片。"""
    lo, hi = np.asarray(lo), np.asarray(hi)
    u = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    v = lo + (hi - lo) * u
    faces = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                      [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    mesh = v[faces[:, [0, 1, 2, 0, 2, 3]]].reshape(-1, 3, 3)
    return dict(name=name, mesh=mesh.astype(np.float32), volume=float(np.prod(hi - lo)),
                bbox=np.array([lo, hi]))


def _slab(name, z0, z1, **kw):
    m = dict(material(name, "glass"), ior=1., mu_s=0., mu_a=0., loading=3.)
    m.update(kw)
    return _box(name, (-64, -64, z0), (64, 64, z1)), m


def _rect(a, b, h=10):
    """正对朗伯点源的矩形接收比例。a、b 为两个方向的半宽。"""
    x, y = math.hypot(a, h), math.hypot(b, h)
    return (2 / math.pi) * (a / x * math.atan(b / x) + b / y * math.atan(a / y))


def _angular_average(fn, exponent):
    """余弦幂光源的半球期望值，独立用一维 Gauss–Legendre 积分计算。"""
    x, w = np.polynomial.legendre.leggauss(96)
    u = (x + 1) / 2
    return float((w * (exponent + 1) * u**exponent * fn(u)).sum() / 2)


def _beer(tau, exponent):
    return _angular_average(lambda u: np.exp(-tau / u), exponent)


class TransportTests(unittest.TestCase):
    def _run(self, *objects, **changes):
        # 手造几何直接传给 simulate，测试不读取装配缓存或 STEP。
        cfg = dict(source=[0., 0., 0.], detector=[0., 0., 10.], axis="+Z",
                   rotation=0., led_size=0., mcd=[100, 0, 0], exponent=1.,
                   width=20., roi=8., roi_mode="circle", pixels=31, angle=30.,
                   rays=120_000, max_bounces=80, seed=907,
                   materials=[m for _, m in objects])
        cfg.update(changes)
        forced=os.getenv('RAYLAB_TEST_ASSEMBLY_BACKEND')
        if forced:
            cfg['backend']=forced
        result = simulate(cfg, parts=[p for p, _ in objects])
        self.assertIn(result['compute_backend'],('optix','cuda','metal','cpu'))
        if forced:
            self.assertEqual(result['compute_backend'],forced)
        emitted = 2 * math.pi * np.asarray(cfg["mcd"]) * .001 / (cfg["exponent"] + 1)
        self.assertAlmostEqual(result["emitted"], emitted.sum(), delta=1e-10)
        np.testing.assert_allclose(result["channel_flux"], emitted, atol=1e-12)
        budget = result["channel_budget"]
        self.assertTrue((budget >= 0).all())
        np.testing.assert_allclose(budget.sum(axis=1), emitted, atol=1e-10)
        for i, key in enumerate(("captured", "escaped", "absorbed", "truncated")):
            self.assertAlmostEqual(result[key], budget[:, i].sum(), delta=1e-10)
        self.assertAlmostEqual(result["part_absorbed"].sum(), result["absorbed"], delta=1e-10)
        area = (cfg["width"] / cfg["pixels"] / 1000) ** 2
        projected = math.pi * math.sin(math.radians(cfg["angle"]))**2
        np.testing.assert_allclose(result["rgb"].sum(axis=(1, 2)) * area, budget[:, 0], atol=1e-10)
        np.testing.assert_allclose(result["rgb"].sum(axis=0), result["grid"])
        np.testing.assert_allclose(result["rgb_luminance"].sum(axis=0), result["luminance"])
        self.assertAlmostEqual(result["luminance"].sum() * area * projected, result["cone_flux"], delta=1e-10)
        self.assertLess(result["truncated"] / result["emitted"], 5e-4)
        self.assertLessEqual(result["boundary_flux"], result["truncated"] + 1e-10)
        return result

    def _check_fraction(self, actual, p, n):
        # 对 [0,1] 权重，方差上界为 p(1-p)。有限板边界误差预留 0.0001。
        self.assertAlmostEqual(actual, p, delta=5 * math.sqrt(max(0, p * (1-p)) / n) + 1e-4)

    def test_lambertian_square_cone_and_rgb(self):
        n, mcd = 140_000, np.array([100, 200, 50])
        ignored = (_box("ignored", (-5, -5, 1), (5, 5, 2)), material("ignored", "ignore"))
        res = self._run(ignored, mcd=mcd.tolist(), rays=n)
        # 30° 锥完全落入接收面。每个通道独立抽样并按轴向 mcd 比例折算为 lm。
        flux = math.pi * mcd / 1000
        area = (.020 / 31)**2
        cone = res["rgb_luminance"].sum(axis=(1, 2)) * area * math.pi / 4
        for ch in range(3):
            self._check_fraction(res["channel_budget"][ch, 0] / flux[ch], _rect(10, 10), n)
            self._check_fraction(cone[ch] / flux[ch], .25, n)
        self.assertAlmostEqual(res["direct_flux"], res["captured"], delta=1e-12)
        self.assertEqual(res["absorbed"] + res["scatter_flux"] + res["reflected_flux"], 0)

    def test_specular_wall_by_mirror_image(self):
        n, rho = 250_000, .64
        mirror = _box("side", (5, -32, -1), (6, 32, 11))
        coating = dict(material("side", "opaque", rho), specular=1.)
        res = self._run((mirror, coating), rays=n)
        # 侧镜 x=5 将 [5,20] 映回 [-10,5]，直接光来自 [-10,5]。
        direct = (_rect(10, 10) + _rect(5, 10)) / 2
        reflected = rho * (_rect(20, 10) - _rect(5, 10)) / 2
        # 方位角满足 |tan φ| < 32/5，且射线在接收平面前碰到侧壁。
        phi, q = math.atan(32 / 5), 5 / math.hypot(5, 10)
        loss = (1 - rho) * (phi - q * math.atan(q * math.tan(phi))) / math.pi
        for key, probability in (("direct_flux", direct), ("reflected_flux", reflected),
                                 ("captured", direct + reflected), ("absorbed", loss)):
            self._check_fraction(res[key] / res["emitted"], probability, n)
        self.assertAlmostEqual(res["wall_flux"], res["reflected_flux"], delta=1e-12)

    def test_scattering_slab_ballistic_beer_lambert(self):
        # 基准 3‰；消光积分使用每个入射角对应的板内长度 d/cosθ。
        n, m, mu_s, mu_a = 125_000, 5, .38, .07
        for loading in (1.5, 3., 6.):
            with self.subTest(loading=loading):
                plate = _slab("diffuser", 1, 3, mu_s=mu_s, mu_a=mu_a, g=.65, loading=loading)
                res = self._run(plate, width=128., rays=n, exponent=m)
                expected = _beer(2 * (mu_a + mu_s * loading / 3), m)
                self._check_fraction(res["direct_flux"] / res["emitted"], expected, n)
                self.assertAlmostEqual(res["captured"], res["scatter_flux"] + res["direct_flux"], delta=1e-10)
                self.assertGreater(res["absorbed"], 0)

    def test_lossless_fresnel_plate(self):
        n, m, index = 250_000, 5, 1.65
        res = self._run(_slab("plate", 1, 3, ior=index), width=128., rays=n, exponent=m)

        def transmission(u):
            v = np.sqrt(1 - (1 - u**2) / index**2)
            s = ((u - index * v) / (u + index * v))**2
            p = ((index * u - v) / (index * u + v))**2
            r = (s + p) / 2
            # 非偏振标量模型将每次内部完整往返按 R² 叠加。
            return (1 - r) / (1 + r)

        expected = _angular_average(transmission, m)
        self._check_fraction(res["captured"] / res["emitted"], expected, n)
        self.assertEqual(res["absorbed"], 0)
        self.assertAlmostEqual(res["escaped"] + res["captured"], res["emitted"], delta=1e-10)

    def test_henyey_greenstein_trend(self):
        # 同一随机种子下首个散射事件与 g 无关。前向散射应比后向散射透过更多。
        n, m = 135_000, 9
        through, cone, ballistic = [], [], []
        for g in (-.8, 0., .8):
            plate = _slab("hg", 1, 3, mu_s=.55, g=g)
            res = self._run(plate, width=128., exponent=m, rays=n)
            through.append(res["captured"] / res["emitted"])
            cone.append(res["cone_flux"] / res["emitted"])
            ballistic.append(res["direct_flux"] / res["emitted"])
            self.assertEqual(res["absorbed"], 0)
        np.testing.assert_allclose(ballistic, ballistic[0], atol=1e-12)
        self._check_fraction(ballistic[0], _beer(1.1, m), n)
        self.assertTrue(np.all(np.diff(through) > .04), through)
        self.assertGreater(cone[-1] - cone[0], .1)

    def test_two_air_spaced_media_with_rgb_absorption(self):
        # 两片间有 1 mm 空气。每层损耗等于它前后剩余功率的差值。
        n, m = 135_000, 5
        alpha = (.04, .14, .37)
        first = _slab("first", 1, 2, mu_a=.22)
        second = _slab("second", 3, 5, spectral={ch: {"mu_a": a} for ch, a in zip("RGB", alpha)})
        res = self._run(first, second, mcd=[100, 130, 70], width=128., exponent=m, rays=n)
        after_one = _beer(.22, m)
        after_two = np.array([_beer(.22 + 2 * a, m) for a in alpha])
        for k in range(3):
            self._check_fraction(res["channel_budget"][k, 0] / res["channel_flux"][k], after_two[k], n)
        flux = res["channel_flux"]
        losses = [flux.sum() * (1 - after_one), flux @ (after_one - after_two)]
        np.testing.assert_allclose(res["part_absorbed"] / flux.sum(), np.array(losses) / flux.sum(), atol=.0015)
        self.assertEqual(res["boundary_flux"], 0)


if __name__ == "__main__":
    unittest.main()
