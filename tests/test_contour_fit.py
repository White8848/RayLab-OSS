"""End-to-end geometric checks for fitting a single safe support on a CAD face."""
from unittest import TestCase

import numpy as np
from matplotlib.path import Path

from contour_fit import fit_contour
from optimize_mesh import PlaneDomain

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


def _perimeter(points, interval=.01):
    # Include the interiors of long edges. Endpoints alone can miss a crossing.
    edges = np.roll(points, -1, axis=0) - points
    return np.vstack([p + d * np.linspace(0., 1., max(2, int(np.ceil(np.linalg.norm(d)/interval)) + 1))[:, None]
                      for p, d in zip(points, edges)])


class ContourFitTests(TestCase):
    def setUp(self):
        self.plate = _box('plate', (-6., -5., 1.), (6., 5., 3.))

    def fit(self, *obstacles, clearance=.4, outward=.6, inward=.6, wall=.4, contour=()):
        parts = [self.plate, *obstacles]
        result = fit_contour(parts, 0, 7, clearance=clearance, outward=outward, inward=inward,
                             wall=wall, contour=contour)
        p = result.points
        self.assertIsInstance(p, np.ndarray)
        self.assertEqual(p.shape[1], 2)
        self.assertGreaterEqual(len(p), 3)
        self.assertTrue(np.isfinite(p).all())
        q = np.roll(p, -1, axis=0)
        area = abs((p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0]).sum()) / 2
        self.assertAlmostEqual(result.area_mm2, area, places=5)
        self.assertGreater(area, 0.)
        # Pass the actual loop to the same topology and collision checks as a search.
        patch = PlaneDomain(parts, 0, 7).region_patch(p)
        np.testing.assert_allclose(patch.limits(outward, inward, wall),
                                   (outward, inward), atol=2.e-5, rtol=0.)
        self.assertTrue((np.abs(p) <= np.array([6., 5.]) - clearance + 1.e-5).all())
        return result

    def test_plain_face_keeps_almost_the_entire_inset_rectangle(self):
        old = self.plate['mesh'].copy()
        result = self.fit(clearance=.5)
        self.assertEqual((result.components, result.cuts), (1, 0))
        self.assertGreater(result.area_mm2, .9 * 11. * 9.)
        self.assertLessEqual(result.area_mm2, 11. * 9. + 1.e-5)
        np.testing.assert_array_equal(self.plate['mesh'], old)

    def test_side_obstacle_depends_on_swept_depth_and_lateral_clearance(self):
        # Its face spans the plate, even though all obstacle vertices lie outside.
        ledge = _box('ledge', (3., -10., 3.25), (9., 10., 4.))
        near = self.fit(ledge, clearance=.5)
        self.assertLessEqual(near.points[:, 0].max(), 2.5 + 1.e-5)
        self.assertGreater(near.area_mm2, .85 * 8. * 9.)
        clear = self.fit(ledge, clearance=.5, outward=.1)
        self.assertGreater(clear.points[:, 0].max(), 5.)
        self.assertGreater(clear.area_mm2, near.area_mm2)

    def test_central_post_opens_a_slot_without_losing_either_flank(self):
        post = _box('post', (-1., -.7, 3.1), (1., .7, 4.))
        result = self.fit(post, clearance=.5)
        self.assertEqual((result.components, result.cuts), (1, 1))
        self.assertFalse(Path(result.points).contains_point((0., 0.)))
        self.assertGreater(result.area_mm2, .75 * 11. * 9.)
        # Point-to-rectangle distance includes the four rounded corner clearances.
        gap = np.maximum(np.abs(_perimeter(result.points)) - [1., .7], 0.)
        self.assertGreaterEqual(np.linalg.norm(gap, axis=1).min(), .5 - 1.e-5)

    def test_divider_selects_only_the_larger_connected_component(self):
        fin = _box('fin', (1.5, -7., 3.1), (1.8, 7., 3.8))
        result = self.fit(fin, clearance=.3)
        self.assertEqual((result.components, result.cuts), (2, 0))
        self.assertLessEqual(result.points[:, 0].max(), 1.2 + 1.e-5)
        self.assertGreater(result.area_mm2, .85 * 6.9 * 9.4)

    def test_a_subpixel_rib_is_not_missed_and_only_blocks_the_relevant_direction(self):
        rib = _box('rib', (-1.703, -7., 3.02), (-1.7029, 7., 3.4))
        # The 0.1 micrometre rib is much thinner than a raster cell.
        result = self.fit(rib, clearance=.17)
        self.assertEqual(result.components, 2)
        self.assertGreaterEqual(result.points[:, 0].min(), -1.7029 + .17 - 1.e-5)
        inward = self.fit(rib, clearance=.17, outward=0.)
        self.assertEqual(inward.components, 1)
        self.assertGreater(inward.area_mm2, 100.)

    def test_hole_in_trimmed_cad_face_becomes_a_flat_slot(self):
        if __package__:
            from .test_optimize_mesh import OptimiseMeshTests
        else:
            from test_optimize_mesh import OptimiseMeshTests
        fixture = OptimiseMeshTests()
        fixture.setUp()
        plate = fixture.plate_with_hole()
        domain = PlaneDomain([plate], 0, 7)
        result = fit_contour([plate], 0, 7, clearance=.2)
        self.assertEqual(result.cuts, 1)
        xy = result.points + domain.info['center'][:2]
        self.assertFalse(Path(xy).contains_point((0., 0.)))
        gap = np.maximum(np.abs(_perimeter(xy)) - 1., 0.)
        self.assertGreaterEqual(np.linalg.norm(gap, axis=1).min(), .2 - 1.e-5)
        self.assertGreater(result.area_mm2, 75.)
        patch = domain.region_patch(result.points, 96)
        fixture.check_closed(patch.deform([.2, -.1, 0.])[0])

    def test_equal_nominal_wall_and_travel_allow_for_float32_rounding(self):
        plate = _box('thin plate', (-6., -5., 26.75), (6., 5., 27.749998))
        result = fit_contour([plate], 0, 7, outward=1., inward=.2, wall=.8)
        self.assertGreater(result.area_mm2, 100.)
        with self.assertRaises(ValueError):
            fit_contour([plate], 0, 7, outward=1., inward=.21, wall=.8)

    def test_drawn_concave_limit_is_not_shrunk_by_edge_clearance_again(self):
        drawn = [(-4., -3.), (4., -3.), (4., 0.), (0., 0.), (0., 3.), (-4., 3.)]
        result = self.fit(clearance=.7, contour=drawn + [drawn[0]])
        self.assertGreater(result.area_mm2, .9 * 36.)
        self.assertLessEqual(result.area_mm2, 36. + 1.e-5)
        self.assertTrue(Path(drawn).contains_points(_perimeter(result.points), radius=1.e-5).all())

    def test_wall_must_survive_the_requested_inward_travel(self):
        self.fit(wall=1.8, inward=.1)
        for wall, inward in ((1.8, .6), (2.1, 0.)):
            with self.subTest(wall=wall, inward=inward), self.assertRaises(ValueError):
                fit_contour([self.plate], 0, 7, wall=wall, inward=inward)

    def test_fully_blocked_and_invalid_requests_fail_without_partial_results(self):
        lid = _box('lid', (-8., -8., 3.1), (8., 8., 3.7))
        with self.assertRaises(ValueError):
            fit_contour([self.plate, lid], 0, 7)
        for args in (dict(clearance=6.), dict(clearance=-.1), dict(clearance=np.nan),
                     dict(outward=-1.), dict(inward=np.inf), dict(wall=-.1),
                     dict(contour=[(-1., -1.), (1., 1.), (-1., 1.), (1., -1.)])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                fit_contour([self.plate], 0, 7, **args)
