"""Mesh integrity, analytical bounds and clearances for planar optimisation."""
from unittest import TestCase

import numpy as np

from optimize_mesh import (Patch, PlaneDomain, SCALES, _recover_edges, check_contour, describe,
                           height_at, height_bounds, plane_axes)
from step_loader import _closed_mesh

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class OptimiseMeshTests(TestCase):
    def setUp(self):
        self.part = _box('plate', (-5, -5, 1), (5, 5, 3))

    def check_closed(self, part):
        _, repairs, volume, _ = _closed_mesh(part['mesh'].copy(), part['face_ids'])
        self.assertEqual(repairs, 0)
        self.assertAlmostEqual(volume, part['volume'], places=8)
        self.assertAlmostEqual(volume, part['mesh_volume'], places=8)

    def test_two_triangle_plane_both_directions_with_shared_seam(self):
        m = self.part['mesh'].copy()
        self.part['mesh'].flags.writeable = False
        info = describe(self.part, 7)
        np.testing.assert_allclose(info['center'], [0, 0, 3])
        np.testing.assert_allclose(info['normal'], [0, 0, 1])
        self.assertEqual(info['outline'].shape, (4, 2, 2))
        np.testing.assert_allclose(np.abs(info['outline']), 5.)
        self.assertAlmostEqual(info['radius'], 5., places=4)
        patch = Patch([self.part], 0, 7, 4.5)
        for h in (-.4, 0., .4):
            part = patch.deform([h, 0., 0.])[0]
            self.check_closed(part)
            self.assertAlmostEqual(part['volume'], 200 + np.pi * 4.5**2 * h / 5, delta=.02)
            self.assertAlmostEqual(part['bbox'][1, 2], 3 + max(0., h), places=6)
            self.assertAlmostEqual(part['centroid'][0], 0., places=6)
            self.assertAlmostEqual(part['centroid'][1], 0., places=6)
            self.assertEqual(np.sign(part['centroid'][2] - 2), np.sign(h))
            np.testing.assert_array_equal(part['mesh'][part['face_ids'] != 7], m[self.part['face_ids'] != 7])
        np.testing.assert_array_equal(self.part['mesh'], m)

    def test_oblique_face_uses_outward_normal(self):
        u = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))[0]
        self.part['mesh'] = (self.part['mesh'] @ u + [21, -31, 80]).astype('f')
        patch = Patch([self.part], 0, 4, 3, resolution=32)
        np.testing.assert_allclose(patch.normal, -u[2], atol=1.e-6)
        part = patch.deform([.1, .2, -.05])[0]
        self.check_closed(part)
        top = part['mesh'][part['face_ids'] == 4]
        self.assertAlmostEqual(((top - patch.center) @ patch.normal).max(), .25, places=5)

    def test_inner_face_axes_are_stable_near_minus_y(self):
        for n in ([0., -1., 0.], [-1.e-8, -1., 2.e-8], [2.e-8, -1., -1.e-8]):
            uv = plane_axes(n)
            np.testing.assert_allclose(uv, [[1, 0], [0, 0], [0, 1]], atol=3.e-8)
            np.testing.assert_allclose(uv.T @ uv, np.eye(2), atol=1.e-14)
            np.testing.assert_allclose(np.cross(*uv.T), n, atol=1.e-14)
        patch = Patch([self.part], 0, 9, .5, offset=(1., .25))
        np.testing.assert_allclose(patch.center, [1., -5., 2.25])

    def test_rotated_ellipse_vertex_heights_volume_and_centroid(self):
        patch = Patch([self.part], 0, 7, 3.5, offset=(1., -1.2), aspect=.4, angle=36.)
        np.testing.assert_allclose(patch.center, [1., -1.2, 3.])
        coeff = [.5, -.2, .1]
        result = patch.deform(coeff)[0]
        self.check_closed(result)
        xyz = result['mesh'][result['face_ids'] == 7].reshape(-1, 3) - patch.center
        cos, sin = np.cos(np.deg2rad(36)), np.sin(np.deg2rad(36))
        u, v = xyz[:, 0]*cos + xyz[:, 1]*sin, xyz[:, 1]*cos - xyz[:, 0]*sin
        t = ((u/3.5)**2 + (v/1.4)**2)[:, None]
        expected = np.maximum(0., 1. - t/np.square(SCALES))**4 @ coeff
        np.testing.assert_allclose(xyz[:, 2], expected, atol=3.e-7)
        added = (np.pi * 3.5 * 1.4 / 5.) * np.dot(coeff, np.square(SCALES))
        self.assertAlmostEqual(result['volume'], 200 + added, delta=.01)
        first_moment = (result['volume'] - 200.) * patch.center[:2]
        np.testing.assert_allclose(result['centroid'][:2] * result['volume'], first_moment, atol=1.e-5)

    def test_bounds_and_obstacles_follow_actual_ellipse(self):
        obstacle = _box('thin fin', (-1., 3.4, 3.1), (1., 3.5, 3.3))
        domain = PlaneDomain([self.part, obstacle], 0, 7)
        # Only the long axis projects onto the thin fin in this orientation.
        vertical = domain.patch(4., aspect=.25, angle=90.)
        horizontal = domain.patch(4., aspect=.25)
        self.assertAlmostEqual(vertical.limits(2., 1., .5)[0], .1, places=5)
        self.assertEqual(horizontal.limits(2., 1., .5)[0], 2.)
        with self.assertRaisesRegex(ValueError, '穿透'):
            vertical.deform([.2, 0, 0])
        # Out of bounds for a circle, but the entire ellipse fits after offset.
        moved = domain.patch(4., offset=(0., 3.), aspect=.25)
        self.assertAlmostEqual(moved.limits(2., 1., .5)[0], .1, places=5)
        self.check_closed(moved.deform([.05, 0., 0.])[0])
        with self.assertRaisesRegex(ValueError, '边界'):
            domain.patch(4., offset=(0., 3.), aspect=.25, angle=45.)
        with self.assertRaisesRegex(ValueError, '中心'):
            domain.patch(1., offset=(10., 0.))

    def plate_with_hole(self, center=(0., 0.), half_size=(1., 1.)):
        square = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        xy = np.vstack([square*5, square*half_size + center])
        vertices = np.vstack([np.column_stack([xy, np.full(8, z)]) for z in (3., 1.)])
        quads = []
        for i in range(4):
            j = (i + 1) % 4
            quads.extend([[i, j, j+4, i+4], [i+8, i+12, j+12, j+8],
                          [i, i+8, j+8, j], [i+4, j+4, j+12, i+12]])
        tris = np.array(quads)[:, [0,1,2,0,2,3]].reshape(-1,3)
        return dict(self.part, mesh=vertices[tris].astype('f'),
                    face_ids=np.repeat(np.tile([7,4,8,9], 4), 2))

    def test_centroid_on_trim_gets_interior_origin_for_custom_regions(self):
        # The face centroid (-1, 0) falls exactly on the hole's left edge.
        plate = self.plate_with_hole((1.5, 0.), (2.5, 4.))
        domain = PlaneDomain([plate], 0, 7)
        self.assertGreater(domain.info['radius'], .5)
        origin = domain.info['center'][:2]
        uv = [[-4., -3.], [-2., -3.], [-2., 3.], [-4., 3.]] - origin
        patch = domain.region_patch(check_contour(plate, 7, uv))
        self.check_closed(patch.deform([.1, 0., 0.])[0])

    def test_hole_inside_ellipse_rejected_even_if_its_perimeter_fits(self):
        square = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        plate = self.plate_with_hole()
        domain = PlaneDomain([plate], 0, 7)
        origin = domain.info['center'][:2]
        with self.assertRaisesRegex(ValueError, '中心'):
            domain.patch(.4, offset=-origin)
        with self.assertRaisesRegex(ValueError, '边界'):
            domain.patch(3., offset=[1.5, 0.] - origin, aspect=.8)
        safe = domain.patch(3., offset=[0., 3.] - origin, aspect=.35, angle=-5.)
        self.check_closed(safe.deform([.1, 0., 0.])[0])
        for edge in (square, 2 * square, 5 * square, square + [1., 0.]):
            with self.assertRaisesRegex(ValueError, '孔洞|边界'):
                domain.region_patch(edge - origin)
        band = square * [4., 1.] + [0., 3.] - origin
        self.check_closed(domain.region_patch(band).deform([.15, 0., 0.])[0])

    def test_concave_region_has_fixed_seam_and_ignores_blocker_in_cutout(self):
        # The upper right notch and the blocker inside it lie outside the region.
        loop = np.array([[-3., -3.], [3., -3.], [3., 0.], [0., 0.], [0., 3.], [-3., 3.]])
        fin = _box('fin', (.5, .5, 3.1), (2., 2., 4.))
        domain = PlaneDomain([self.part, fin], 0, 7)
        patch = domain.region_patch(loop, offset=(-1., -.5), aspect=.7, angle=30.)
        np.testing.assert_allclose(patch.center, [-1., -.5, 3.])
        self.assertAlmostEqual(patch.radius, np.hypot(3., 3.))
        self.assertEqual(patch.limits(.5, 1., 1.5)[0], .5)
        result = patch.deform([.3, .1, 0., .03, .02])[0]
        self.check_closed(result)
        x, y, z = result['mesh'][result['face_ids'] == 7].reshape(-1, 3).T
        outside = (abs(x) >= 3.) | (abs(y) >= 3.) | ((x >= 0.) & (y >= 0.))
        np.testing.assert_array_equal(z[outside], 3.)
        self.assertGreater(z.max(), 3.1)
        self.assertGreater(np.sum((x == 0.) & (y > 0.)), 10)
        shifted = domain.region_patch(loop, offset=(.5, -1.))
        self.assertIs(shifted._cells, patch._cells)
        self.assertFalse(np.array_equal(shifted._weights, patch._weights))
        self.assertEqual(shifted.limits(1., 1., 1.), patch.limits(1., 1., 1.))
        blocker = _box('bar', (-4., 1., 3.25), (4., 1.3, 3.6))
        crossed = PlaneDomain([self.part, blocker], 0, 7).region_patch(loop)
        self.assertAlmostEqual(crossed.limits(1., .6, .8)[0], .25, places=5)
        with self.assertRaisesRegex(ValueError, '穿透'):
            crossed.deform([.3, 0., 0.])

    def test_region_follows_outer_trim_but_cannot_split_adjacent_faces(self):
        outline = [[-5, -5], [5, -5], [5, 5], [-5, 5]]
        loop = check_contour(self.part, 7, outline + [outline[0]])
        patch = PlaneDomain([self.part], 0, 7).region_patch(loop)
        self.assertEqual(patch.limits(.4, .4, .8), (.4, .4))
        result = patch.deform([.1, -.2, .1, .1, .1])[0]
        self.check_closed(result)
        np.testing.assert_array_equal(result['mesh'][result['face_ids'] != 7],
                                      self.part['mesh'][self.part['face_ids'] != 7])
        for invalid in ([[-2., -2.], [5., -2.], [4., 0.]],
                        [[-2., -2.], [6., -2.], [4., 0.]]):
            with self.assertRaises(ValueError):
                check_contour(self.part, 7, invalid)

    def test_region_retains_disjoint_original_triangles_exactly(self):
        part = self.part
        keep = part['face_ids'] != 7
        corners = np.array([[-5,-5,3], [5,-5,3], [5,5,3], [-5,5,3], [0,0,3]], 'f')
        top = corners[[[0,1,4], [1,2,4], [2,3,4], [3,0,4]]]
        part = dict(part, mesh=np.vstack([part['mesh'][keep], top]),
                    face_ids=np.r_[part['face_ids'][keep], np.full(4, 7, 'i')])
        domain = PlaneDomain([part], 0, 7)
        patch = domain.region_patch([[-1,2], [1,2], [1,4], [-1,4]])
        result = patch.deform([.25, 0., 0.])[0]
        self.check_closed(result)
        np.testing.assert_array_equal(result['mesh'][result['face_ids'] == 7][:3], top[[0,1,3]])

    def test_limits_detect_obstacle_even_with_no_vertex_inside_disk(self):
        blocker = _box('blocker', (-10, -10, 3.3), (10, 10, 4.))
        patch = Patch([self.part, blocker], 0, 7, 2)
        out, inward = patch.limits(10, 10, .8)
        self.assertAlmostEqual(out, .3, places=5)
        self.assertAlmostEqual(inward, 1.2, places=5)
        self.assertLess(out, .3)
        self.assertEqual(patch.limits(.2, 1., 2.), (.2, 0.))
        # An equal nominal thickness represented at float32 precision.
        thin = _box('thin', (-5, -5, 1.1), (5, 5, 2.1))
        self.assertEqual(Patch([thin], 0, 7, 2.).limits(.2, .2, 1.), (.2, 0.))
        self.assertIs(patch.deform([.2, 0, 0])[1], blocker)
        with self.assertRaisesRegex(ValueError, '穿透'):
            patch.deform([.31, 0, 0])
        with self.assertRaisesRegex(ValueError, '壁厚'):
            patch.limits(10, 10, 2.1)
        with self.assertRaisesRegex(ValueError, '穿透'):
            patch.deform([-2., 0., 0.])

    def test_recover_trim_edge_through_multiple_triangles(self):
        # A long straight side of a trimmed slot can cut several Delaunay edges.
        xy = np.array([[0., 0.], [1., -1.], [2., -1.], [3., 0.], [2., 1.], [1., 1.]])
        cells = np.array([[0, 1, 5], [1, 2, 5], [2, 4, 5], [2, 3, 4]])
        fixed = _recover_edges(xy, cells, np.array([[0, 3]]))
        self.assertEqual(len(fixed), 4)
        self.assertEqual(np.sum(np.any(fixed == 0, 1) & np.any(fixed == 3, 1)), 2)
        a, b, c = xy[fixed].transpose(1, 0, 2)
        v, w = b - a, c - a
        double_areas = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
        self.assertTrue(np.all(double_areas > 0))
        self.assertAlmostEqual(double_areas.sum(), 8.)

    def test_height_bounds_include_annular_extrema(self):
        t = np.linspace(0., 1., 10001)
        basis = np.maximum(0., 1 - (t[:, None] / SCALES)**2)**4
        for c in ([0, 0, 0], [.5, -.8, .3], [-.4, .91, -.35], [0., 0., -.8]):
            h = basis @ c
            low, high = height_bounds(c)
            self.assertAlmostEqual(low, h.min(), places=6)
            self.assertAlmostEqual(high, h.max(), places=6)
            self.assertLessEqual(low, h.min() + 1.e-12)
            self.assertGreaterEqual(high, h.max() - 1.e-12)

    def test_signed_tilt_and_fourth_order_seam(self):
        c = [0., 0., 0., .3, -.4]
        self.assertEqual(height_bounds(c), (-.5, .5))
        self.assertAlmostEqual(height_at(c, 1/3, 0), .3)
        self.assertAlmostEqual(height_at(c, 0, 1/3), -.4)
        self.assertAlmostEqual(height_at(c, -.2, .8/3), -.5)
        # At every support boundary the disappearing term is O(distance^4).
        for component, radius in ((c, 1.), ([0., 1., 0.], .68), ([0., 0., 1.], .4)):
            h = height_at(component, radius * np.array([.9998, .9999, 1., 1.1]), 0.)
            np.testing.assert_array_equal(h[2:], 0.)
            self.assertAlmostEqual(h[0] / h[1], 16., delta=.01)

    def test_tilt_extrema_cover_signed_diameter_and_nearly_radial_profiles(self):
        r = np.linspace(-1., 1., 50001)
        for c in ([.1, .4, -.6, -.25, .49], [-.33, .4, .72, .2, -.03],
                  [.8, .5, -.78, 1.e-18, -4.e-19], [.4, -.25, .03, 1.1, -.12]):
            axis = c[3:] / np.hypot(*c[3:])
            h = height_at(c, axis[0]*r, axis[1]*r)
            low, high = height_bounds(c)
            self.assertLessEqual(low, h.min() + 1.e-12)
            self.assertGreaterEqual(high, h.max() - 1.e-12)
            np.testing.assert_allclose([low, high], [h.min(), h.max()], atol=1.e-7)

    def test_tilt_mesh_rotates_with_ellipse_and_both_lobes_respect_obstacles(self):
        blocker = _box('fin', (-4, -4, 3.35), (4, 4, 4.))
        patch = Patch([self.part, blocker], 0, 7, 3., aspect=.5, angle=90., offset=(-.5, 1.))
        radial = [.1, -.1, .2]
        a = patch.deform(radial)[0]
        b = patch.deform(radial + [0., 0.])[0]
        np.testing.assert_array_equal(a['mesh'], b['mesh'])
        for sign in (-1., 1.):
            c = [0., 0., 0., .15*sign, -.2*sign]
            result = patch.deform(c)[0]
            self.check_closed(result)
            self.assertAlmostEqual(result['volume'], self.part['volume'], delta=1.e-4)
            x, y, z = (result['mesh'][result['face_ids'] == 7].reshape(-1, 3) - patch.center).T
            np.testing.assert_allclose(z, height_at(c, y/3., -x/1.5), atol=3.e-7)
            with self.assertRaisesRegex(ValueError, '穿透'):
                # Each component fits separately but their combined peak exceeds the gap.
                patch.deform([0., 0., 0., .3*sign, -.25*sign])

    def test_reject_unsupported_faces_and_parameters(self):
        with self.assertRaises(ValueError):
            describe(dict(self.part, face_ids=None), 7)
        with self.assertRaises(ValueError):
            describe(self.part, -1)
        with self.assertRaises(ValueError):
            Patch([self.part], 0, 7, 5.1)
        for options in (dict(offset=[2]), dict(offset=[0, np.inf]), dict(angle=np.nan),
                        dict(aspect=0.), dict(aspect=1.01)):
            with self.assertRaises(ValueError):
                Patch([self.part], 0, 7, 2., **options)
        with self.assertRaises(ValueError):
            height_bounds([0, np.nan, 0])
        with self.assertRaises(ValueError):
            height_bounds([0, 0, 0, 1])
        with self.assertRaises(ValueError):
            height_at([0, 0, 0, 1., np.nan], 0., 0.)
        self.part['mesh'][2, 0, 2] += .03
        with self.assertRaisesRegex(ValueError, '平面'):
            describe(self.part, 7)
