"""Exercise custom region support, boundary continuity and project replay."""
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import assembly
from assembly_studio import Job
from contour_io import read_contour
from optimize_export import save_variant
from optimize_mesh import PlaneDomain, height_bounds
from optimize_region import region_frame, region_profile, region_weights, region_window
from plane_optimize import Settings, optimize

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


LOOP = [(-6, -4), (5, -4), (5, -1), (1, -1), (1, 1), (5, 1), (5, 4), (-6, 4)]


class CustomRegionTests(unittest.TestCase):
    def test_edges_vanish_to_fourth_order_and_notch_stays_flat(self):
        outside = [(2., 0.), (7., 0.), (0., -4.), (1., 1.), (1., 0.), (4., -1.)]
        np.testing.assert_array_equal(region_window(LOOP, outside), 0.)
        _, _, width = region_frame(LOOP)
        d = width * .001
        a, b = region_window(LOOP, [(0., -4 + d), (0., -4 + d / 2)])
        self.assertAlmostEqual(a / b, 16., places=3)
        self.assertGreater(region_window(LOOP, [(2., 1.5)])[0], 0.)

    def test_moving_the_field_never_clips_the_outline_to_an_ellipse(self):
        pts = [(-5., -3.), (4., 2.5), (3., 0.), (6., 1.)]
        for offset in [(-3., -1.), (2., 2.)]:
            basis = region_weights(LOOP, pts, offset, .3, 70.)
            self.assertTrue((basis[:2, 0] > 0).all())
            np.testing.assert_array_equal(basis[2:], 0.)

    def test_both_displayed_sections_use_the_mesh_height_function(self):
        shape = dict(offset=(-1.3, .2), aspect=.6, angle=37.)
        coef = [.4, -.27, .1, .06, -.2]
        low, high = height_bounds(coef)
        center = region_frame(LOOP)[0] + shape['offset']
        for short in (True, False):
            t, h = region_profile(LOOP, shape, coef, minor=short)
            angle = np.deg2rad(shape['angle'] + 90 * short)
            xy = center + t[:, None] * [np.cos(angle), np.sin(angle)]
            np.testing.assert_allclose(h, region_weights(LOOP, xy, **shape) @ coef)
            self.assertTrue(np.all((low <= h) & (h <= high)))
            self.assertGreater(np.ptp(h), 0.)

    def test_optimize_export_reopen_and_replay_custom_region(self):
        parts = [_box('plate', (-9, -9, 5), (9, 9, 7))]
        cfg = dict(assembly.default_project(), materials=[assembly.material('plate', 'glass')],
                   axis='+Z', detector=[0., 0., 12.], width=17., roi=7., pixels=51,
                   mcd=[0., 100., 0.], led_size=.8, seed=42, backend='cpu')
        settings = Settings(contour=np.array(LOOP), rounds=1, rays=10_000)
        ramp = np.broadcast_to(np.linspace(.4, 1.6, 51), (51, 51))

        def trace(config, model):
            grid = ramp if model is parts else np.ones_like(ramp)
            return dict(grid=grid, roi_mask=np.ones_like(grid, dtype=bool), backend='cpu',
                        emitted=1., truncated=0., boundary_flux=0.)

        with patch.object(assembly, 'simulate', side_effect=trace):
            result = optimize(cfg, parts, 0, 7, settings)
        self.assertIsNotNone(result)
        with tempfile.TemporaryDirectory() as directory:
            path = save_variant(directory, *result)
            job = Job('open', path=path)
            with patch('assembly_studio.warm_view'):
                job.run()
            self.assertIsNone(job.problem, job.problem)
            report = json.loads((path.parent / 'surface.json').read_text('utf-8'))
            self.assertEqual(report['region'], 'contour')
            self.assertNotIn('radii_mm', report)
            polygon = read_contour(path.parent / 'contour.csv')
            np.testing.assert_allclose(polygon, LOOP)
            np.testing.assert_allclose(report['contour_uv_mm'], polygon)
            replay = PlaneDomain(parts, 0, 7).region_patch(polygon, 96, **report['shape'])
            np.testing.assert_allclose(replay.center, report['center_mm'])
            recovered = replay.deform(report['coefficients_mm'])
            np.testing.assert_array_equal(recovered[0]['mesh'], job.parts[0]['mesh'])
