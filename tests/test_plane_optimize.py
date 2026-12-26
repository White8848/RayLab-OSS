"""Check planar optimisation against a real plate and controlled optical fields."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

import assembly
from optimize_mesh import Patch, height_bounds
from plane_optimize import Settings, optimize, profile
from surface_tools import mesh_tag

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class PlaneOptimizeTests(unittest.TestCase):
    def setUp(self):
        self.parts = [_box('plate', (-9, -9, 5), (9, 9, 7))]
        selector = dict(type='cad', id=7, tag=mesh_tag(self.parts[0]))
        glass = assembly.material('plate', 'glass')
        glass['surfaces'] = [dict(mode='interface', selector=selector)]
        self.cfg = dict(assembly.default_project(), materials=[glass], axis='+Z',
                        detector=[0., 0., 12.], width=17., roi=7., pixels=51,
                        mcd=[0., 100., 0.], led_size=.8, seed=42,
                        backend='cpu', strict_backend=True, cpu_threads=1)
        self.settings = Settings(radius=7.5, wall=1., retention=.9, rounds=1, rays=60_000)

    def search(self, **kwargs):
        return optimize(self.cfg, self.parts, 0, 7, self.settings, **kwargs)

    def test_cpu_plate_refined_on_independent_seeds_without_editing_inputs(self):
        original, part = deepcopy(self.cfg), deepcopy(self.parts[0])
        events = []
        result = self.search(progress=events.append)
        self.assertIsNotNone(result)
        cfg, parts, report = result
        self.assertEqual(self.cfg, original)
        self.assertEqual(self.parts[0].keys(), part.keys())
        for key, value in part.items():
            np.testing.assert_array_equal(self.parts[0][key], value)
        self.assertNotEqual(mesh_tag(parts[0]), mesh_tag(part))
        self.assertEqual(cfg['materials'][0]['surfaces'][0]['selector']['tag'], mesh_tag(parts[0]))
        assembly.validate(cfg, parts)
        baseline, best = report['baseline'], report['candidate']
        self.assertLess(best['cv'], baseline['cv'])
        self.assertGreaterEqual(best['uniformity'], baseline['uniformity'])
        self.assertEqual(len({self.cfg['seed'], *(r['seed'] for r in report['verification'])}), 3)
        for pair in report['verification']:
            self.assertGreaterEqual(pair['candidate']['mean'],
                                    self.settings.retention * pair['baseline']['mean'])
        self.assertTrue(events[-1]['passed'])
        self.assertEqual(events[-1]['done'], events[-1]['total'])

    def test_cancellation_stops_before_first_trace(self):
        with patch.object(assembly, 'simulate') as trace:
            with self.assertRaises(InterruptedError):
                self.search(cancelled=lambda: True)
            trace.assert_not_called()

    def test_offset_ellipse_can_be_found_starting_from_flat_and_replayed(self):
        self.settings = replace(self.settings, radius=4., max_offset=1.5, min_aspect=.55)
        original = np.broadcast_to(np.linspace(.4, 1.6, 51), (51, 51))
        uniform = np.ones_like(original)
        deform = Patch.deform

        def tag(patch, c):
            parts = deform(patch, c)
            parts[0]['chosen'] = (np.linalg.norm(patch.offset) > .1 and
                                  patch.aspect < .9 and patch.angle == 45)
            return parts

        def trace(cfg, parts):
            return self.fake_field(uniform if parts[0].get('chosen') else original)

        with patch.object(Patch, 'deform', tag), patch.object(assembly, 'simulate', side_effect=trace):
            _, parts, report = self.search()
        shape = report['shape']
        self.assertGreater(np.linalg.norm(shape['offset']), .1)
        self.assertLessEqual(np.linalg.norm(shape['offset']), self.settings.max_offset + 1.e-10)
        self.assertGreaterEqual(shape['aspect'], self.settings.min_aspect)
        self.assertLess(shape['aspect'], 1.)
        self.assertEqual(shape['angle'], 45.)
        replay = Patch(self.parts, 0, 7, 4., resolution=96, **shape)
        np.testing.assert_allclose(replay.center, report['center_mm'])
        np.testing.assert_array_equal(parts[0]['mesh'], replay.deform(report['coefficients_mm'])[0]['mesh'])

    def test_asymmetric_tilt_is_optimized_without_moving_circle(self):
        self.settings = replace(self.settings, move_center=False, elliptical=False)
        baseline = np.broadcast_to(np.linspace(.5, 1.5, 51), (51, 51))
        def trace(cfg, parts):
            z = parts[0]['mesh'][parts[0]['face_ids'] == 7, :, 2]
            return self.fake_field(np.ones_like(baseline) if z.min() < 7 < z.max() else baseline)

        with patch.object(assembly, 'simulate', side_effect=trace):
            _, _, report = self.search()
        c = report['coefficients_mm']
        self.assertEqual(len(c), 5)
        self.assertNotEqual(c[3], 0)
        self.assertEqual(report['shape']['aspect'], 1.)
        np.testing.assert_array_equal(report['center_mm'], report['original_center_mm'])
        lo, hi = height_bounds(c)
        self.assertGreaterEqual(lo, -self.settings.inward)
        self.assertLessEqual(hi, self.settings.outward)
        _, long = profile(self.settings.radius, c)
        _, short = profile(self.settings.radius, c, minor=True)
        self.assertFalse(np.allclose(long, long[::-1]))
        np.testing.assert_allclose(short, 0.)

    def test_reward_tracks_fixed_dark_tiles_and_preserves_disabled_options(self):
        original = np.broadcast_to(np.linspace(.4, 1.6, 51), (51, 51))
        # Flat field lowers CV more, but the second design lights the original
        # dark edge better. Its new darkest edge is on the opposite side.
        a = np.full_like(original, .94)
        b = np.broadcast_to(np.linspace(1.6, .8, 51), original.shape)
        def trace(cfg, parts):
            if parts is self.parts:
                return self.fake_field(original)
            z = parts[0]['mesh'][parts[0]['face_ids'] == 7, :, 2]
            return self.fake_field(a if z.min() < 7. else b)

        with patch.object(assembly, 'simulate', side_effect=trace):
            self.settings = replace(self.settings, move_center=False, elliptical=False,
                                    asymmetric=False, dark_weight=0.)
            _, _, contrast = self.search()
            self.settings = replace(self.settings, dark_weight=1.)
            _, _, dark = self.search()
        self.assertEqual(len(dark['coefficients_mm']), 3)
        self.assertEqual(len(dark['ranking']), 2)
        search_keys = {entry['seed'] for entry in dark['ranking']}
        self.assertEqual(len(search_keys), 1)
        self.assertTrue(search_keys.isdisjoint({dark['search_seed'], *(p['seed'] for p in dark['verification'])}))
        self.assertEqual(dark['dark_tile_indices'], contrast['dark_tile_indices'])
        self.assertAlmostEqual(contrast['candidate']['dark_mean'], .94)
        self.assertGreater(dark['candidate']['dark_mean'], 1.4)
        self.assertLess(dark['candidate']['p10'], dark['candidate']['dark_mean'])
        self.assertGreater(dark['candidate']['cv'], contrast['candidate']['cv'])

    def test_bound_checks_for_new_settings(self):
        for kwargs in (dict(max_offset=-.01), dict(max_offset=np.inf), dict(min_aspect=.2),
                       dict(min_aspect=1.001), dict(dark_weight=-.1), dict(dark_weight=1.1),
                       dict(dark_weight=np.nan), dict(asymmetric='off')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(self.settings, **kwargs).check()

    def test_reject_changing_roi_or_mesh_bound_selector(self):
        with patch.object(assembly, 'simulate') as trace:
            self.cfg.update(roi_mode='face', roi_face=dict(part=0, id=7))
            with self.assertRaisesRegex(ValueError, '评价区'):
                self.search()
            self.cfg['roi_mode'] = 'circle'
            self.cfg['materials'][0]['surfaces'][0]['selector'] = dict(type='triangle', seed=2)
            with self.assertRaisesRegex(ValueError, '三角片'):
                self.search()
            trace.assert_not_called()

    def test_a_lower_cv_cannot_override_worse_p10_p90(self):
        # A single hotspot increases CV but leaves both baseline percentiles equal.
        spike = np.ones((51, 51))
        spike[24:27, 24:27] = 10.
        ramp = np.broadcast_to(np.linspace(.9, 1.3, 51), spike.shape)
        old, new = [assembly.roi_stats(img, 17., 7.)[0] for img in (spike, ramp)]
        self.assertLess(new['cv'], old['cv'])
        self.assertLess(new['uniformity'], old['uniformity'])
        with patch.object(assembly, 'simulate', side_effect=lambda cfg, parts:
                          self.fake_field(spike if parts is self.parts else ramp)):
            self.assertIsNone(self.search())

    def test_luminance_search_skips_unreliable_trials_only(self):
        self.settings = replace(self.settings, field='luminance')
        original = np.broadcast_to(np.linspace(.5, 1.5, 51), (51, 51))
        uniform = np.ones_like(original)
        trials = []

        def trace(cfg, parts):
            result = self.fake_field(uniform)
            result['luminance'] = original if parts is self.parts else uniform
            if parts is not self.parts:
                trials.append(cfg['seed'])
                if len(trials) == 1:
                    result['boundary_flux'] = .1
            return result

        with patch.object(assembly, 'simulate', side_effect=trace):
            _, _, report = self.search()
        self.assertEqual(report['rejected_trials'], 1)
        self.assertEqual(report['candidate']['cv'], 0.)
        bad = dict(self.fake_field(original), truncated=.1)
        with patch.object(assembly, 'simulate', return_value=bad):
            with self.assertRaisesRegex(ValueError, '未解算'):
                self.search()

    def test_one_failed_retention_check_vetoes_a_good_pooled_mean(self):
        baseline = np.broadcast_to(np.linspace(.6, 1.4, 51), (51, 51))
        candidate = np.ones_like(baseline)
        checks = []

        def trace(cfg, parts):
            if parts is self.parts:
                return self.fake_field(baseline)
            if cfg['seed'] == self.cfg['seed']:
                return self.fake_field(candidate)
            checks.append(cfg['seed'])
            return self.fake_field(candidate * (.8 if len(checks) == 1 else 1.2))

        events = []
        with patch.object(assembly, 'simulate', side_effect=trace):
            self.assertIsNone(self.search(progress=events.append))
        self.assertEqual(len(set(checks)), 2)
        self.assertFalse(events[-1]['passed'])
        self.assertAlmostEqual(events[-1]['base']['mean'], events[-1]['metrics']['mean'])

    @staticmethod
    def fake_field(img):
        return dict(grid=img, roi_mask=np.ones_like(img, dtype=bool), backend='cpu',
                    emitted=1., truncated=0., boundary_flux=0.)
