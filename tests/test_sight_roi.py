"""Geometry-only checks for a source-visible CAD evaluation region."""
import unittest

import numpy as np

from assembly import face_mask, project_stats


def scene(axis='+Y'):
    # In both frames columns increase along +X. Rows increase along +Z for
    # the +Y detector and along +Y for the -Z detector.
    sign = 1 if axis == '+Y' else -1

    def point(u, v, depth):
        w = 10. + sign * depth
        return [u, w, v] if axis == '+Y' else [u, v, w]

    def sheet(depth, left=6., right=14., bottom=8., top=16.):
        corners = np.array([point(u, v, depth) for u, v in (
            (left, bottom), (right, bottom), (right, top), (left, top)
        )], dtype=np.float32)
        return dict(name='sheet', mesh=corners[[[0, 1, 2], [0, 2, 3]]],
                    face_ids=np.array([7, 7], dtype=np.int32),
                    bbox=np.stack((corners.min(0), corners.max(0))))

    # At half the sight distance this rectangle projects to [10,13] x [10,12].
    # The two full opaque sheets lie outside the segment being tested.
    parts = [sheet(5.), sheet(2., 9.5, 11., 11.5, 12.5),
             sheet(-1.), sheet(4.5), sheet(1.)]
    cfg = dict(axis=axis, detector=point(10., 12., 5.01), pixels=64, width=8.,
               source=point(9., 13., 0.), enabled=True, extra_sources=[],
               mcd=[0., 1., 0.], roi_mode='face', roi=4.,
               roi_face=dict(part=0, id=7, sight=dict(enabled=True, axis=axis,
                                                       plane=10. + 4. * sign)),
               materials=[dict(name=str(i), kind=kind) for i, kind in enumerate(
                   ('glass', 'opaque', 'opaque', 'opaque', 'glass'))])
    return cfg, parts


class SightRoiTests(unittest.TestCase):
    def test_world_plane_perspective_and_array_orientation(self):
        for axis in ('+Y', '-Z'):
            with self.subTest(axis=axis):
                cfg, parts = scene(axis)
                expected = np.ones((64, 64), dtype=bool)
                expected[16:32, 32:56] = False
                mask = face_mask(cfg, parts)
                self.assertEqual(mask.dtype, np.bool_)
                np.testing.assert_array_equal(mask, expected)
                # Extremely bright blocked pixels must not enter any quantile.
                stats, roi = project_stats(cfg, np.where(expected, 7., 1.e6), parts)
                np.testing.assert_array_equal(roi, expected)
                self.assertAlmostEqual(stats['mean'], 7.)
                self.assertAlmostEqual(stats['uniformity'], 1.)
                self.assertEqual(stats['tiles'], 58)

    def test_disabled_preserves_legacy_mask(self):
        cfg, parts = scene()
        cfg['roi_face']['sight']['enabled'] = False
        disabled = face_mask(cfg, parts)
        del cfg['roi_face']['sight']
        legacy = face_mask(cfg, parts)
        self.assertTrue(legacy.all())
        np.testing.assert_array_equal(disabled, legacy)

    def test_only_opaque_parts_occlude(self):
        cfg, parts = scene()
        for kind in ('glass', 'ignore'):
            with self.subTest(kind=kind):
                cfg['materials'][1]['kind'] = kind
                self.assertTrue(face_mask(cfg, parts).all())

    def test_invalid_axis_and_outside_reference_plane(self):
        for axis, other, before, after in [('+Y', '-Y', 9., 15.5), ('-Z', '+Z', 11., 4.5)]:
            for sight_axis, plane in ((other, 14. if axis == '+Y' else 6.),
                                       (axis, before), (axis, after)):
                with self.subTest(axis=axis, sight_axis=sight_axis, plane=plane):
                    cfg, parts = scene(axis)
                    cfg['roi_face']['sight'].update(axis=sight_axis, plane=plane)
                    with self.assertRaises(ValueError):
                        face_mask(cfg, parts)

    def test_additional_active_light_rejected(self):
        cfg, parts = scene()
        cfg['extra_sources'] = [dict(source=[10., 10., 12.], enabled=True, mcd=[0., 1., 0.])]
        with self.assertRaises(ValueError):
            face_mask(cfg, parts)

    def test_complete_shadow_rejected(self):
        cfg, parts = scene()
        cfg['materials'][4]['kind'] = 'opaque'
        with self.assertRaises(ValueError):
            face_mask(cfg, parts)
