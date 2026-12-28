"""Geometric checks for receiver colours on the depth-tested CAD mesh."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5.QtCore import QPoint
from PyQt5.QtWidgets import QApplication, QFileDialog

from assembly import default_project, material, simulate
from assembly_plot import Viewport, field, view_axes
from assembly_studio import MainWindow

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


LOW, MID, HIGH = (16, 38, 65), (143, 219, 173), (166, 30, 26)


class ReceiverOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = QApplication.instance() or QApplication([])

    def scene(self, parts, result, **settings):
        cfg = default_project()
        cfg.update(axis='+Z', detector=[0., 0., 3.], width=4., pixels=4,
                   materials=[material(p['name']) for p in parts])
        cfg.update(settings)
        self.view = v = Viewport()
        self.addCleanup(v.close)
        v.resize(413, 303)
        v.model(cfg, parts, dict(paths=[], path_rgb=[], parts=parts, **result))
        v.clip_axis = -1
        v.orient('front')
        return v

    def render(self, layer):
        self.view.set_receiver_layer(layer)
        self.view._render_mesh()
        return self.view._buffer[..., :3].copy()

    def pixel(self, x, y, z):
        v = self.view
        axes = view_axes(v.azimuth, v.elevation)
        scale, center = v._camera(axes, v._receiver())
        offset = (np.array([x, y, z])-v.origin) @ axes[:2].T
        col, row = np.rint((center + offset*[scale, -scale])*v.ss).astype(int)
        return row, col

    def test_incident_grid_tracks_rotated_face_and_offset_negative_x_detector(self):
        plate = _box('plate', (0, -3, -4), (1, 4, 3))
        grid = np.zeros((4, 4))
        grid[0, 1], grid[3, 2] = 16., 8.
        v = self.scene([plate], dict(incident_grid=grid), axis='-X', detector=[-4., 1., -.5],
                       incident_face=dict(part=0, id=12))
        v.azimuth, v.elevation = 67., 21.
        v.pan += [7., -9.]
        plain = self.render('off')
        hits, triangles = v.hit.copy(), v.tri_hit.copy()
        image = self.render('incident')
        # For -X, columns increase with Y and rows with Z, regardless of view.
        for row, col, color in [(0, 1, HIGH), (1, 0, LOW), (3, 2, MID)]:
            p = self.pixel(1., 1.+col-1.5, -.5+row-1.5)
            self.assertIn(v.tri_hit[p], (6, 7))
            np.testing.assert_array_equal(image[p], color)
        outside = self.pixel(1., -2., .5)
        self.assertIn(v.tri_hit[outside], (6, 7))
        np.testing.assert_array_equal(image[outside], plain[outside])
        np.testing.assert_array_equal(v.hit, hits)
        np.testing.assert_array_equal(v.tri_hit, triangles)
        np.testing.assert_array_equal(self.render('off'), plain)
        # Reproject after orbiting, at the fractional sampling scale used during a drag.
        v.resize(1101, 621)
        v.azimuth, v.elevation = 105., -25.
        v.set_receiver_layer('incident', log=True)
        with patch.object(v, 'devicePixelRatioF', return_value=1.5):
            v._render_mesh(preview=True)
        self.assertEqual(v.ss, 1.5)
        y, x = self.pixel(1., .5, -2.)
        self.assertEqual(v._sample_at(QPoint(round(x/v.ss), round(y/v.ss))), 1)
        np.testing.assert_array_equal(v._buffer[y, x, :3], HIGH)
        np.testing.assert_array_equal(v._buffer[self.pixel(1., 1.5, 1.)][:3], LOW)

    def test_occlusion_visibility_and_section_fill(self):
        plate = _box('plate', (-2, -2, 0), (2, 2, 1))
        cover = _box('cover', (-.5, -.5, 1.5), (.5, .5, 2))
        v = self.scene([plate, cover], dict(incident_grid=np.ones((4, 4))),
                       incident_face=dict(part=0, id=7))
        plain = self.render('off')
        image = self.render('incident')
        p = self.pixel(.1, .2, 1.)
        self.assertEqual(v.hit[p], 1)
        np.testing.assert_array_equal(image[v.hit == 1], plain[v.hit == 1])
        v.visible[1] = False
        image = self.render('incident')
        self.assertEqual(v.hit[p], 0)
        np.testing.assert_array_equal(image[p], HIGH)
        v.clip_axis, v.clip_fraction = 2, .25
        plain = self.render('off')
        self.assertEqual((v.hit[p], v.tri_hit[p]), (0, -1))
        np.testing.assert_array_equal(self.render('incident'), plain)

    def test_face_totals_are_keyed_by_part_and_highlight_is_reversible(self):
        parts = [_box('left', (-3, -1, 0), (-1, 1, 1)), _box('right', (1, -1, 0), (3, 1, 1))]
        watch = [dict(part=1, id=7, name='b'), dict(part=0, id=7, name='a')]
        # The auxiliary screen is not a CAD face and must not set the colour range.
        v = self.scene(parts, dict(receiver_flux={'a': 4., 'b': 8., 'aux': 80.},
                                   receiver_absorbed={'a': 2., 'b': 0.}), watch_faces=watch,
                       aux_screen=dict(name='aux', center=[0., 0., 5.], width=4.))
        flux = self.render('flux')
        left, right = self.pixel(-2., .25, 1.), self.pixel(2., .25, 1.)
        np.testing.assert_array_equal(flux[left], MID)
        np.testing.assert_array_equal(flux[right], HIGH)
        absorbed = self.render('absorbed')
        np.testing.assert_array_equal(absorbed[left], HIGH)
        np.testing.assert_array_equal(absorbed[right], LOW)
        v.highlight_face(0, [2, 3])
        marked = self.render('absorbed')
        self.assertTrue(np.any(marked[v.hit == 0] != absorbed[v.hit == 0]))
        np.testing.assert_array_equal(marked[v.hit == 1], absorbed[v.hit == 1])
        v.clear_face()
        np.testing.assert_array_equal(self.render('absorbed'), absorbed)

    def test_large_receiver_covers_every_visible_row_and_clears_offscreen(self):
        plate = _box('plate', (-2, -2, 0), (2, 2, 1))
        v = self.scene([plate], dict(receiver_flux={'front': 10.}),
                       watch_faces=[dict(part=0, id=7, name='front')])
        v.resize(847, 539)
        v.pan += [8., -75.]
        image = self.render('flux')
        self.assertTrue(v._shown)
        visible = v.tri_hit >= 0
        self.assertGreater(visible.sum(), 150_000)
        np.testing.assert_array_equal(v._samples == 0, visible)
        self.assertTrue(np.all(image[visible] == HIGH))
        v.pan += [1000., 0.]
        self.render('flux')
        self.assertFalse(v._shown)
        self.assertTrue(np.all(v._samples == -1))
        self.assertFalse(v._buffer.any())

    def test_simultaneous_incident_maps_share_scale_but_not_samples(self):
        parts = [_box('left', (-2, -1, 0), (0, 1, 1)), _box('right', (0, -1, .5), (2, 1, 2))]
        # Both parts use face ID 7. Bind right first and populate different
        # cells so reusing the primary map for both faces will fail.
        grids = np.zeros((2, 4, 4))
        grids[0, 1, 2] = 16.
        grids[1, 2, 0] = 8.
        v = self.scene(parts, dict(incident_grids=grids, incident_grid=grids[0]),
                       incident_face=dict(part=1, id=7), extra_incident_faces=[dict(part=0, id=7)])
        for angle in (0., 17., -21.):
            v.azimuth = angle
            image = self.render('incident')
            a, b = self.pixel(-1.5, .5, 1.), self.pixel(.5, -.5, 2.)
            np.testing.assert_array_equal(image[a], MID)
            np.testing.assert_array_equal(image[b], HIGH)
            self.assertEqual(v._samples[a], 16 + 2*4)
            self.assertEqual(v._samples[b], 1*4 + 2)
            self.assertEqual(v._layer.values[v._samples[a]], 8.)
        np.testing.assert_array_equal(field(v.result, 'incident:1')[0], grids[1])
        v.visible[1] = False
        image = self.render('incident')
        np.testing.assert_array_equal(image[a], MID)
        self.assertEqual(v._samples[b], -1)

    def test_tilted_and_projected_faces_share_scale_and_track_their_own_cells(self):
        # The tilted faces lie entirely outside the main detector footprint.
        parts = [_box('ignored', (-1, -1, -2), (1, 1, -1)),
                 _box('left', (-3.6, -1, 0), (-1.6, 1, 1)),
                 _box('plate', (-1, -1, 0), (1, 1, 1)),
                 _box('right', (1.6, -1, 0), (3.6, 1, 1))]
        for part in (parts[1], parts[3]):
            mesh = part['mesh']
            mesh[:, :, 2] += .35*(mesh[:, :, 0] - mesh[:, :, 0].mean())
            part['bbox'] = np.array([mesh.min(axis=(0, 1)), mesh.max(axis=(0, 1))])
        # First triangle splits AB. The next triangle splits BC at 1/3,
        # then CA at 1/2. The second tilted face uses different cuts.
        surfaces = [
            dict(triangles=np.array([2, 3]), starts=np.array([0, 2]), counts=np.array([2, 3]),
                 cuts=np.array([0, 1, 2], np.uint8)),
            None,
            dict(triangles=np.array([2, 3]), starts=np.array([0, 2]), counts=np.array([2, 2]),
                 cuts=np.array([2, 1], np.uint8)),
        ]
        grids = np.zeros((3, 4, 4))
        grids[0].flat[:5] = [10., 2., 1., 5., 0.]
        grids[1, 1, 1] = 5.
        grids[2].flat[:4] = [5., 0., 10., 1.]
        mats = [material(p['name']) for p in parts]
        mats[0]['kind'] = 'ignore'
        v = self.scene(parts, dict(incident_grids=grids, incident_surfaces=surfaces),
                       incident_face=dict(part=3, id=7), materials=mats, width=2.,
                       extra_incident_faces=[dict(part=2, id=7), dict(part=1, id=7)])
        v.visible[0] = False
        # Use physical points inside each leaf, independent of the lookup code.
        a, b, c = parts[3]['mesh'][2]
        points = [(0, .7*a + .1*b + .2*c), (1, .1*a + .7*b + .2*c)]
        a, b, c = parts[3]['mesh'][3]
        points += [(2, .2*a + .7*b + .1*c), (3, .1*a + .2*b + .7*c), (4, .7*a + .1*b + .2*c)]
        points += [(16 + 5, (-.25, -.25, 1.))]
        a, b, c = parts[1]['mesh'][2]
        points += [(32, .1*a + .2*b + .7*c), (33, .7*a + .2*b + .1*c)]
        a, b, c = parts[1]['mesh'][3]
        points += [(34, .2*a + .7*b + .1*c), (35, .2*a + .1*b + .7*c)]
        for angle, preview in [(0., False), (18., True), (-14., False)]:
            v.azimuth, v.elevation = angle, angle*.6
            v.pan += [2., -1.]
            v.set_receiver_layer('incident', log=preview)
            v._render_mesh(preview=preview)
            for cell, point in points:
                p = self.pixel(*point)
                self.assertEqual(v._samples[p], cell)
                np.testing.assert_array_equal(v._buffer[p][:3], v._layer.colors[cell])
                if not preview:
                    y, x = p
                    self.assertEqual(v._sample_at(QPoint(int(x/v.ss), int(y/v.ss))), cell)
            if not preview:
                np.testing.assert_array_equal(v._layer.colors[[0, 21, 32, 33]], [HIGH, MID, MID, LOW])

    def test_curved_receiver_separates_front_and_back_at_the_same_projection(self):
        # One cylindrical CAD face with one measurement cell per triangle.
        angle = np.arange(8)*np.pi/4
        lower = np.column_stack([np.sin(angle), -np.ones(8), np.cos(angle)])
        ring = np.vstack([lower, lower + [0., 2., 0.]])
        sides = [[i, (i+1)%8, (i+1)%8 + 8, i+8] for i in range(8)]
        mesh = ring[np.array(sides)[:, [0, 1, 2, 0, 2, 3]]].reshape(-1, 3, 3)
        cylinder = dict(name='cylinder', mesh=mesh, bbox=[[-1., -1., -1.], [1., 1., 1.]],
                        face_ids=np.full(16, 21, np.int32))
        surface = dict(triangles=np.arange(16), starts=np.arange(16), counts=np.ones(16, np.int32),
                       cuts=np.empty(0, np.uint8))
        grids = np.arange(16.).reshape(1, 4, 4)
        v = self.scene([cylinder], dict(incident_grids=grids, incident_surfaces=[surface]),
                       incident_face=dict(part=0, id=21))
        for direction, triangle in [('front', 0), ('back', 7)]:
            v.orient(direction)
            self.render('incident')
            p = self.pixel(.45, -.1, 0.)
            self.assertEqual(v.tri_hit[p], triangle)
            self.assertEqual(v._samples[p], triangle)
            self.assertEqual(v._layer.values[v._samples[p]], triangle)
        v.visible[0] = False
        self.render('incident')
        self.assertFalse(v._shown)

    def test_lateral_beam_colors_only_its_true_surface_cell(self):
        # The beam is perpendicular to the screen axis and misses its footprint.
        part = _box('box', (-1, -2, 1), (1, 2, 3))
        cfg = default_project()
        cfg.update(axis='+Z', detector=[0., 0., 4.], width=1.6, roi=.7, pixels=7, rays=256,
                   materials=[material('box', rho=0.)], incident_face=dict(part=0, id=12),
                   backend='cpu', cpu_threads=1, source_mode='rays', ray_flux_lm=1., mcd=[100, 0, 0])
        with tempfile.TemporaryDirectory() as folder:
            beam = Path(folder) / 'beam.csv'
            beam.write_text('x,y,z,dx,dy,dz,weight\n4,1.267,1.64347,-1,0,0,1\n', encoding='utf8')
            cfg['ray_csv'] = str(beam)
            result = simulate(cfg, parts=[part])
        self.assertAlmostEqual(result['incident_flux'], 1.)
        bright, = np.flatnonzero(result['incident_grid'])
        fields = {key: result[key] for key in ('incident_grids', 'incident_surfaces')}
        v = self.scene([part], fields, **cfg)
        for angle in [72., 90., 120.]:
            v.azimuth = angle
            image = self.render('incident')
            p = self.pixel(1., 1.267, 1.64347)
            self.assertEqual(v._samples[p], bright)
            np.testing.assert_array_equal(image[p], HIGH)
            np.testing.assert_array_equal(image[self.pixel(1., -1., 2.25)], LOW)

    def test_surface_rows_open_3d_and_export_world_coordinates_instead_of_an_xy_image(self):
        w = MainWindow()
        self.enterContext(patch.object(w, 'confirm', return_value=True))
        self.enterContext(patch.object(w, 'store_layout'))
        self.addCleanup(w.close)
        # Drain the map's queued draw while its parent is still alive.
        self.addCleanup(self.app.processEvents)
        parts = [_box('plate', (-2, -2, 1), (2, 2, 2))]
        cfg = default_project()
        cfg.update(axis='+Z', detector=[0., 0., 5.], source=[3., 0., 0.], width=6., roi=2.,
                   pixels=11, rays=4096, exponent=1., cutoff=1.e-8, materials=[material('plate', rho=0.)],
                   incident_face=dict(part=0, id=12), extra_incident_faces=[dict(part=0, id=4)])

        def solve():
            result = simulate(dict(cfg, backend='cpu', cpu_threads=1), parts=parts)
            w.assign(SimpleNamespace(task='simulate', cfg=cfg, result=result, parts=parts, path='test.step'))
            w.busy(False)
            w.refresh()

        solve()
        with self.assertRaises(ValueError):
            field(w.result, 'incident')
        for combo in (w.map_mode, w.profile_mode):
            self.assertEqual(combo.currentData(), 'incident:1')
        w.show_receiver(1, 0)
        self.assertEqual(w.pages.currentIndex(), 1)
        w.receiver_layer.setCurrentIndex(w.receiver_layer.findData('off'))
        w.show_receiver(0, 0)
        self.assertEqual(w.pages.currentIndex(), 0)
        self.assertEqual(w.view._layer.mode, 'incident')
        cfg.pop('extra_incident_faces')
        solve()
        self.assertEqual(w.map_mode.currentData(), 'luminance')
        self.assertFalse(w.map_mode.model().item(w.map_mode.findData('incident')).isEnabled())
        export, = w.surface_export.actions()
        with patch('sys.excepthook') as exception, patch.object(w, 'export_result') as callback:
            w.export_menu.actions()[1].trigger()
            exception.assert_not_called()
            callback.assert_called_once_with('csv')
        with tempfile.TemporaryDirectory() as folder, patch.object(w, 'error') as error:
            filename = Path(folder) / 'side.csv'
            with patch('sys.excepthook') as exception, patch.object(QFileDialog, 'getSaveFileName',
                                                                  return_value=(str(filename), '')):
                export.trigger()
                exception.assert_not_called()
            error.assert_not_called()
            data = np.loadtxt(filename, encoding='utf-8-sig', delimiter=',', skiprows=1)
        self.assertEqual(data.shape, (121, 6))
        np.testing.assert_allclose(data[:, 0], 2.)
        self.assertAlmostEqual(data[:, 3].sum(), 4.)
        np.testing.assert_allclose(data[:, 4], w.result['incident_grid'].ravel())
        self.assertGreater(data[:, 5].sum(), 0.)
        self.assertAlmostEqual(data[:, 5].sum(), w.result['incident_flux'])

    def test_workspace_shows_only_current_results_and_remembers_view_choices(self):
        w = MainWindow()
        self.enterContext(patch.object(w, 'confirm', return_value=True))
        self.enterContext(patch.object(w, 'store_layout'))
        self.addCleanup(w.close)
        self.addCleanup(self.app.processEvents)
        parts = [_box('plate', (-2, -2, 1), (2, 2, 2))]
        cfg = default_project()
        cfg.update(axis='+Z', detector=[0., 0., 5.], width=6., roi=2., pixels=11,
                   rays=256, cutoff=1.e-8, exponent=1., materials=[material('plate')],
                   watch_faces=[dict(part=0, id=4, name='front')])

        def assign(task):
            result = simulate(dict(cfg, backend='cpu', cpu_threads=1), parts=parts) if task == 'simulate' else None
            w.assign(SimpleNamespace(task=task, cfg=cfg, result=result, parts=parts, path='test.step'))
            w.busy(False)
            w.refresh()

        assign('import')
        layers = w.receiver_layer
        self.assertFalse(layers.isEnabled())
        assign('simulate')
        self.assertEqual(w.view._layer.mode, 'flux')
        self.assertFalse(layers.model().item(layers.findData('incident')).isEnabled())
        self.assertEqual(w.view.ray_count, 0)
        cfg['incident_face'] = dict(part=0, id=4)
        assign('simulate')
        self.assertEqual(w.view._layer.mode, 'incident')
        w.view.orient('back')
        w.view._render_mesh()
        self.assertTrue(w.view._shown)
        np.testing.assert_array_equal(w.view._layer.values, w.result['incident_grid'].ravel())
        w.pending_edit()
        self.assertIsNone(w.view._layer)
        self.assertIsNone(w.view._samples)
        w.project['width'] += 1.
        w.refresh()
        self.assertFalse(layers.isEnabled())
        w.history(-1)
        self.assertEqual(w.view._layer.mode, 'incident')
        cfg['extra_incident_faces'] = [dict(part=0, id=7)]
        assign('simulate')
        self.assertEqual(w.receivers.rowCount(), 5)
        w.show_receiver(1, 0)
        self.assertEqual(w.map_mode.currentData(), 'incident:1')
        self.assertEqual(w.profile_mode.currentData(), 'incident:1')
        self.assertIn('面 7', w.chart_note())
        self.assertGreater(w.result['incident_grids'][0].sum(), 0.)
        self.assertEqual(field(w.result, w.map_mode.currentData())[0].sum(), 0.)
        cfg['incident_face'], cfg['extra_incident_faces'][0] = cfg['extra_incident_faces'][0], cfg['incident_face']
        assign('simulate')
        self.assertIn('面 7', w.map_mode.currentText())
        self.assertEqual(w.map_mode.currentData(), 'incident')
        w.ray_limit.setCurrentIndex(w.ray_limit.findData(12))
        layers.setCurrentIndex(layers.findData('off'))
        self.assertEqual(w.view.ray_count, 48)
        assign('simulate')
        self.assertIsNone(w.view._layer)
        layers.setCurrentIndex(layers.findData('absorbed'))
        self.assertEqual(w.view.ray_count, 12)
        assign('import')
        self.assertIsNone(w.view._layer)
        self.assertFalse(layers.isEnabled())

    def test_workspace_builds_only_visible_charts_and_reuses_unchanged_axes(self):
        w = MainWindow()
        self.enterContext(patch.object(w, 'confirm', return_value=True))
        self.enterContext(patch.object(w, 'store_layout'))
        self.addCleanup(w.close)
        self.addCleanup(self.app.processEvents)
        parts = [_box('plate', (-2, -2, 1), (2, 2, 2))]
        cfg = dict(default_project(), axis='+Z', detector=[0., 0., 5.], width=6., roi=2.,
                   pixels=11, rays=256, exponent=1., cutoff=1.e-8, materials=[material('plate')])
        result = simulate(dict(cfg, backend='cpu', cpu_threads=1), parts=parts)

        def assign(data):
            task = 'simulate' if data is not None else 'import'
            w.assign(SimpleNamespace(task=task, cfg=cfg, result=data, parts=parts, path='test.step'))

        assign(result)
        self.assertFalse(w.heat.figure.axes)
        self.assertFalse(w.profile.figure.axes)
        w.pages.setCurrentIndex(1)
        heat = w.map_ax
        self.assertIsNotNone(heat)
        self.assertFalse(w.profile.figure.axes)
        w.pages.setCurrentIndex(2)
        profile = w.profile.figure.axes[0]
        w.pages.setCurrentIndex(0)
        w.pages.setCurrentIndex(1)
        self.assertIs(w.map_ax, heat)
        w.circle.click()
        self.assertIsNot(w.map_ax, heat)
        w.pages.setCurrentIndex(2)
        self.assertIs(w.profile.figure.axes[0], profile)
        w.method.setCurrentIndex(w.method.findData('centre'))
        self.assertIsNot(w.profile.figure.axes[0], profile)
        heat = w.map_ax
        w.profile_mode.setCurrentIndex(w.profile_mode.findData('total'))
        self.assertIs(w.map_ax, heat)
        w.pages.setCurrentIndex(1)
        self.assertIsNot(w.map_ax, heat)
        np.testing.assert_array_equal(w.map_ax.images[0].get_array(), result['grid'])
        w.map_mode.setCurrentIndex(w.map_mode.findData('luminance'))
        assign(dict(result, luminance=np.ones_like(result['luminance'])))
        np.testing.assert_array_equal(w.map_ax.images[0].get_array(), 1.)

        assign(None)
        self.assertIsNone(w.map_ax)
        for canvas in (w.heat, w.profile):
            self.assertFalse(canvas.figure.axes)
            self.assertTrue(canvas.figure.texts)
