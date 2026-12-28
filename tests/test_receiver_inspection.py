"""Result identity, visibility, and feedback after editing a solved project."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5 import QtWidgets as W

import adaptive_trace
from assembly import default_project, material, simulate
from assembly_studio import MainWindow, uniformity_text
from step_loader import save_cache
from surface_receiver import metrics

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        w = self.w = MainWindow()
        self.enterContext(patch.object(w, 'confirm', return_value=True))
        self.enterContext(patch.object(w, 'store_layout'))
        self.addCleanup(w.close)
        self.addCleanup(self.app.processEvents)
        parts = [_box('plate', (-2, -2, 1), (2, 2, 2))]
        cache = self.directory / 'plate.npz'
        save_cache(cache, parts)
        cfg = default_project()
        cfg.update(axis='+Z', detector=[0., 0., 5.], source=[3., 0., 0.], width=6., roi=2.,
                   pixels=11, rays=4096, exponent=1., cutoff=1.e-8, cache=str(cache),
                   materials=[material('plate', rho=0.)], incident_face=dict(part=0, id=4),
                   extra_incident_faces=[dict(part=0, id=12)],
                   watch_faces=[dict(part=0, id=12, name='custom')])
        result = simulate(dict(cfg, backend='cpu', cpu_threads=1), parts=parts)
        w.assign(SimpleNamespace(task='simulate', cfg=cfg, result=result, parts=parts, path='test.step'))
        w.busy(False)
        w.refresh()

    def test_hidden_surface_is_framed_without_overwriting_assembly_camera(self):
        w, v = self.w, self.w.view
        v.resize(600, 380)
        v.visible[0] = False
        v.zoom, v.pan = 1.7, np.array([4., -11.])
        original = (v.azimuth, v.elevation, v.zoom)
        w.show_receiver(1, 0)
        v._render_mesh()
        self.assertEqual(v.focused_face, (0, 12))
        self.assertTrue(v._shown)
        self.assertEqual(np.unique(v._face_ids[v.tri_hit[v.tri_hit >= 0]]).tolist(), [12])
        self.assertFalse(w.exit_face.isHidden())
        w.exit_face_key.activated.emit()
        self.assertEqual((v.azimuth, v.elevation, v.zoom), original)
        np.testing.assert_array_equal(v.pan, [4., -11.])
        self.assertFalse(v.visible[0])
        self.assertIsNone(v.focused_face)
        self.assertFalse(w.exit_face_key.isEnabled())

    def test_matrix_action_follows_active_face_and_data_format(self):
        w = self.w
        w.show_receiver(0, 0)
        w.show_receiver(1, 0)
        self.assertIn('面 12', w.matrix_action.text())
        self.assertFalse(w.image_action.isEnabled())
        out = self.directory / 'surface.csv'
        with patch.object(W.QFileDialog, 'getSaveFileName', return_value=(str(out), '')) as dialog:
            w.matrix_action.trigger()
            self.assertIn('面 12', dialog.call_args.args[2])
        data = np.loadtxt(out, delimiter=',', skiprows=1)
        self.assertEqual(data.shape, (121, 6))
        np.testing.assert_allclose(data[:, 0], 2.)
        self.assertAlmostEqual(data[:, 5].sum(), w.result['incident_results'][1]['flux_lm'])
        w.show_receiver(0, 0)
        self.assertIsNone(w.view.focused_face)
        self.assertTrue(w.image_action.isEnabled())
        out = self.directory / 'plane.csv'
        with patch.object(W.QFileDialog, 'getSaveFileName', return_value=(str(out), '')):
            w.matrix_action.trigger()
        data = np.loadtxt(out, delimiter=',', skiprows=1)
        np.testing.assert_allclose(data[:, 1:], w.result['incident_grids'][0])

    def test_custom_watch_name_does_not_determine_binding_or_export(self):
        w = self.w
        row = w.receivers.rowCount() - 1
        self.assertEqual(w.receivers.item(row, 0).text(), '零件 0 · 面 12')
        self.assertEqual(w.receivers.item(row, 5).text(), 'custom')
        w.show_receiver(row, 3)
        self.assertEqual(w.view.focused_face, (0, 12))
        self.assertEqual(w.view._layer.mode, 'absorbed')
        self.assertFalse(w.matrix_action.isEnabled())
        out = self.directory / 'result.json'
        with patch.object(W.QFileDialog, 'getSaveFileName', return_value=(str(out), '')):
            w.export_result('json')
        watch, = json.loads(out.read_text(encoding='utf-8'))['watch_results']
        self.assertEqual((watch['part'], watch['id'], watch['name']), (0, 12, 'custom'))
        self.assertEqual(watch['flux_lm'], w.result['receiver_flux']['custom'])

    def test_save_after_edit_keeps_last_result_labels_until_undo(self):
        w = self.w
        w.show_receiver(1, 0)
        w.set_field('rays', 7777)
        self.assertIsNone(w.view.focused_face)
        out = self.directory / 'new.raylab'
        with patch.object(W.QFileDialog, 'getSaveFileName', return_value=(str(out), '')), \
                patch.object(w, 'error') as error:
            saved = w.save_project()
            error.assert_not_called()
        self.assertTrue(saved and out.exists())
        self.assertIn('上次', w.badge.text())
        self.assertIn('已保存', w.file_notice.text())
        self.assertIn(f"{w.result['total_rays']:,}", w.stale_note.text())
        labels = [w.metrics_stale, w.preview_stale, w.stale_note]
        self.assertTrue(all(not widget.isHidden() for widget in labels))
        self.assertFalse(w.export.isEnabled())
        w.undo_btn.click()
        self.assertTrue(all(widget.isHidden() for widget in labels))
        self.assertTrue(w.export.isEnabled())

    def test_screen_warning_locates_problem_and_move_is_undoable(self):
        w = self.w
        w.set_field('detector2', 1.5)
        self.assertFalse(w.screen_link.isHidden())
        with patch.object(w, 'launch') as launch:
            w.start()
            launch.assert_not_called()
        self.assertEqual(w.page_stack.currentIndex(), 2)
        w.fix_screen_button.click()
        self.assertGreater(w.project['detector'][2], 2.)
        self.assertTrue(w.screen_warning.isHidden())
        w.undo_btn.click()
        self.assertEqual(w.project['detector'][2], 1.5)
        self.assertFalse(w.screen_warning.isHidden())


class UniformityTests(unittest.TestCase):
    def test_sparse_and_measured_zero_have_distinct_readouts(self):
        dark = metrics(np.r_[np.zeros(99), 1.], np.ones(100))
        lit = metrics(np.r_[np.zeros(20), np.ones(80)], np.ones(100))
        self.assertEqual(dark['nonzero_tiles'], 1)
        self.assertFalse(dark['uniformity_valid'])
        self.assertIn('P90=0', uniformity_text(dark))
        self.assertIn('P90=0', adaptive_trace.summary(dark))
        self.assertTrue(lit['uniformity_valid'])
        self.assertEqual(uniformity_text(lit), '0.00%')
