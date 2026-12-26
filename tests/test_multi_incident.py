"""Independent physical and project checks for multiple incident detectors."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

import adaptive_trace
from assembly import default_project, material, simulate
from raylab_ai import project, runner
from step_loader import save_cache
from transport_config import check_transport, incident_faces, incident_limit, set_incident_faces

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class MultipleIncidentTests(unittest.TestCase):
    def setUp(self):
        self.parts = [_box('window', (-3, -3, 1), (3, 3, 2)),
                      _box('target', (-2, -2, 3), (2, 2, 4))]
        self.cfg = default_project()
        self.cfg.update(materials=[dict(material('window', 'glass'), interface='ideal', mu_a=.33),
                                   material('target', rho=0.)],
                        axis='+Z', detector=[0., 0., 5.], pixels=21, width=8., roi=3., rays=2048,
                        backend='cpu', cpu_threads=1, watch_faces=[dict(part=0, id=7, name='exit')])
        self.faces = [dict(part=0, id=7), dict(part=1, id=4), dict(part=0, id=4)]
        set_incident_faces(self.cfg, self.faces)

    def test_same_seed_individual_runs_match_one_pass(self):
        combined = simulate(self.cfg, parts=self.parts)
        self.assertEqual(combined['incident_grids'].shape, (3, 21, 21))
        for j, face in enumerate(self.faces):
            cfg = deepcopy(self.cfg)
            set_incident_faces(cfg, [face])
            self.assertNotIn('extra_incident_faces', cfg)
            single = simulate(cfg, parts=self.parts)
            self.assertEqual(single['total_rays'], combined['total_rays'])
            self.assertEqual(single['receiver_flux'], combined['receiver_flux'])
            np.testing.assert_array_equal(single['grid'], combined['grid'])
            np.testing.assert_array_equal(single['incident_grid'], combined['incident_grids'][j])
            self.assertEqual(single['incident_flux'], combined['incident_fluxes'][j])
        self.assertGreater(combined['incident_fluxes'][2], combined['incident_fluxes'][0])
        self.assertGreater(combined['incident_fluxes'][0], combined['incident_fluxes'][1])

    def test_batches_pool_every_grid_once_and_check_order(self):
        batches = [simulate(dict(self.cfg, seed=s), self.parts) for s in (42, 87)]
        def merge():
            return adaptive_trace.solve(self.cfg, seeds=[42, 87], parts=self.parts,
                                        simulate=lambda c: batches[int(c['seed'] == 87)])
        pooled = merge()
        for key in ('incident_grids', 'incident_fluxes'):
            np.testing.assert_array_equal(pooled[key], (batches[0][key] + batches[1][key]) / 2)
        np.testing.assert_array_equal(pooled['incident_grid'], pooled['incident_grids'][0])
        for j, row in enumerate(pooled['incident_results']):
            self.assertEqual(row['flux_lm'], pooled['incident_fluxes'][j])
            self.assertAlmostEqual(row['metrics_lx']['mean'],
                                   pooled['incident_grids'][j][pooled['roi_mask']].mean())
        batches[1]['incident_results'].reverse()
        with self.assertRaises(RuntimeError):
            merge()

    def test_project_roundtrip_and_headless_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_cache(path / 'model.npz', self.parts)
            project.write(path / 'project.json', dict(self.cfg, cache='model.npz'))
            cfg = project.open_flat(path / 'project.json')
            self.assertEqual(incident_faces(cfg), self.faces)
            summary = runner.run(dict(cfg, backend='cpu', cpu_threads=1), path / 'results')
            with np.load(path / 'results' / 'fields.npz') as data:
                np.testing.assert_array_equal(data['incident_faces'], [[0, 7], [1, 4], [0, 4]])
                integrated = data['incident_grids'].sum(axis=(1, 2)) * (.008/21)**2
                np.testing.assert_allclose(integrated, [row['flux_lm'] for row in summary['incident_results']])

    def test_reject_duplicates_missing_faces_or_unbounded_allocations(self):
        check_transport(dict(self.cfg, extra_incident_faces=[dict(part=1, id=12)]), self.parts)
        for extra in ([self.faces[0]], [dict(part=1, id=999)]):
            with self.assertRaises(ValueError):
                check_transport(dict(self.cfg, extra_incident_faces=extra), self.parts)
        self.assertEqual(incident_limit(128), 512)
        self.assertEqual(incident_limit(2048), 4)
        with self.assertRaises(ValueError):
            check_transport(dict(self.cfg, pixels=2048, extra_incident_faces=self.faces*2), self.parts)
        self.cfg.pop('incident_face')
        with self.assertRaises(ValueError):
            check_transport(self.cfg, self.parts)

    def test_mixed_surface_batch_and_headless_geometry(self):
        part = self.parts[1]
        # Tilt the target but leave the glass window and screen unchanged.
        part['mesh'][:, :, 2] += .25 * part['mesh'][:, :, 0]
        part['bbox'] = np.stack([part['mesh'].min((0, 1)), part['mesh'].max((0, 1))])
        self.cfg['watch_faces'].append(dict(self.faces[1], name='target'))
        batches = [simulate(dict(self.cfg, seed=s), self.parts) for s in (42, 87)]
        def merge():
            return adaptive_trace.solve(self.cfg, seeds=[42, 87], parts=self.parts,
                                        simulate=lambda c: batches[int(c['seed'] == 87)])
        r = merge()
        row = r['incident_results'][1]
        self.assertEqual(row['mapping'], 'surface')
        self.assertTrue(row['bidirectional'])
        self.assertAlmostEqual(row['area_mm2'], 16 * np.hypot(1., .25))
        self.assertAlmostEqual(row['flux_lm'], r['receiver_flux']['target'])
        self.assertGreater(row['flux_lm'], 0.)
        self.assertAlmostEqual(row['metrics_lx']['mean'] * row['area_mm2'] * 1.e-6, row['flux_lm'])
        np.testing.assert_array_equal(r['incident_grids'],
                                      (batches[0]['incident_grids'] + batches[1]['incident_grids']) / 2)
        batches[1]['incident_surfaces'][1]['cuts'][0] ^= 1
        with self.assertRaisesRegex(RuntimeError, '面元'):
            merge()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_cache(path / 'model.npz', self.parts)
            cfg = dict(self.cfg, cache=str(path / 'model.npz'))
            summary = runner.run(cfg, path / 'out')
            with np.load(path / 'out' / 'fields.npz') as data:
                np.testing.assert_array_equal(data['incident_surface_mask'], [False, True, False])
                x, y, z = data['surface_1_xyz_mm'].T
                np.testing.assert_allclose(z, 3 + .25 * x)
                self.assertTrue((np.abs(y) < 2.).all())
                area = data['surface_1_area_mm2']
                flux = np.dot(data['incident_grids'][1].ravel(), area) * 1.e-6
                self.assertAlmostEqual(flux, summary['incident_results'][1]['flux_lm'])

    def test_surface_area_weighting_and_mesh_resolution(self):
        from surface_receiver import metrics
        stats = metrics(np.array([100., 0., 40.]), np.array([1., 2., 17.]))
        self.assertEqual(stats['mean'], 39.)
        self.assertEqual(stats['p10'], 0.)
        self.assertEqual(stats['p90'], 40.)
        self.assertEqual(stats['peak'], 100.)
        # A single CAD face with 12 facets requires at least 4 x 4 samples.
        self.parts[1]['face_ids'][:] = 4
        check_transport(dict(self.cfg, pixels=4), self.parts)
        with self.assertRaisesRegex(ValueError, '至少 4'):
            check_transport(dict(self.cfg, pixels=3), self.parts)
