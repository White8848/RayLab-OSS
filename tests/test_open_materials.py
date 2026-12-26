"""Compare source values, interpolation and RayLab's RGB transport inputs."""
import math
import unittest

from assembly_gpu import material_buffer
from material_library import _optics
from open_materials import BASE_NM, CATALOG, DEFAULT_RGB, absorption_mm
from optical_data import COMMIT


class OpticalDataTests(unittest.TestCase):
    def test_tables_and_absorption_units(self):
        sample = CATALOG['pmma-mitsubishi']
        self.assertEqual(sample.at(630), (1.49086, 1.77e-7))
        self.assertEqual(sample.at(530), (1.49594, 1.56e-7))
        self.assertEqual(sample.at(460), (1.50114, 1.46e-7))
        self.assertEqual(CATALOG['pc-dedicated'].at(460), (1.61201, 2.43e-7))
        n, k = sample.at(625)
        self.assertAlmostEqual(n, (1.49143 + 1.49086) / 2)
        self.assertAlmostEqual(k, (1.98e-7 + 1.77e-7) / 2, places=15)
        self.assertAlmostEqual(absorption_mm(k, 625), 4 * math.pi * k / .000625, places=12)
        self.assertAlmostEqual(sample.parameters(630)['mu_a'], .00353055174, places=11)

    def test_dispersion_conventions_and_missing_k(self):
        # Formula 1 squares resonance wavelengths, formula 2 uses squared values.
        for key, expected in [('fused-silica', 1.458462342), ('pmma-sultanova', 1.490616363),
                              ('schott-n-bk7', 1.516798438), ('pmma-beadie', 1.492525826),
                              ('noa-61', 1.559740924)]:
            with self.subTest(key=key):
                self.assertAlmostEqual(CATALOG[key].at(BASE_NM)[0], expected, places=8)
        record = CATALOG['pmma-sultanova']
        self.assertIsNone(record.at(600)[1])
        self.assertNotIn('mu_a', record.parameters(600))
        self.assertGreater(CATALOG['schott-n-bk7'].at(600)[1], 0.)

    def test_domain_and_integrity(self):
        self.assertEqual(len(CATALOG), len({r.name for r in CATALOG.values()}))
        self.assertGreaterEqual(len(CATALOG), 47)
        for r in CATALOG.values():
            with self.subTest(key=r.id):
                self.assertIn(COMMIT, r.url)
                self.assertNotIn(' ', r.url)
                for nm in (r.low - .01, r.high + .01, float('nan')):
                    self.assertRaises(ValueError, r.at, nm)
                for nm in range(r.low, r.high + 1):
                    n, k = r.at(nm)
                    self.assertTrue(1 < n < 2)
                    if k is not None:
                        self.assertTrue(0 <= absorption_mm(k, nm) < 1e5)
                self.assertEqual(r.material()['optical_ref']['rgb_nm'], list(DEFAULT_RGB))

    def test_rgb_buffers_use_actual_snapshot(self):
        for record in CATALOG.values():
            with self.subTest(record=record.id):
                wavelengths = (621, 523, 451)
                material = _optics(record.material(wavelengths))
                for channel, nm in enumerate(wavelengths):
                    n, k = record.at(nm)
                    buffer = material_buffer([material], channel)[0]
                    self.assertAlmostEqual(buffer[3], n, places=8)
                    self.assertTrue(math.isclose(buffer[4], absorption_mm(k or 0., nm), rel_tol=1e-8))
                    self.assertEqual(buffer[5], 0.)
