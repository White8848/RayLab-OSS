"""Exercise the shape and dark-region controls without launching a ray trace."""
import os
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from matplotlib.backend_bases import MouseEvent
from PyQt5 import QtWidgets as W

from assembly import default_project, material
from contour_io import read_contour
from plane_dialog import PlaneDialog

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class PlaneDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        plate = _box('plate', (-9, -9, 5), (9, 9, 7))
        cfg = dict(default_project(), materials=[material('plate', 'glass')])
        self.dialog = PlaneDialog(cfg, [plate], 0, 7)
        self.addCleanup(self.dialog.deleteLater)

    def tearDown(self):
        # Finish queued Matplotlib draws before the parent destroys its
        # canvases, including the preview created by the background worker.
        self.app.processEvents()

    def test_controls_round_trip_and_disable_only_their_own_limit(self):
        d = self.dialog
        self.assertEqual(d.settings().field, 'luminance')
        self.assertTrue(d.settings().move_center and d.settings().elliptical)
        self.assertTrue(d.settings().asymmetric)
        d.asymmetric.setChecked(False)
        self.assertFalse(d.settings().asymmetric)
        d.max_offset.setValue(1.75)
        d.min_aspect.setValue(65.)
        d.dark_weight.setValue(80.)
        settings = d.settings()
        self.assertEqual((settings.max_offset, settings.min_aspect, settings.dark_weight),
                         (1.75, .65, .8))
        d.move_center.setChecked(False)
        self.assertFalse(d.settings().move_center or d.max_offset.isEnabled())
        self.assertTrue(d.min_aspect.isEnabled())
        d.elliptical.setChecked(False)
        self.assertFalse(d.settings().elliptical or d.min_aspect.isEnabled())
        d.move_center.setChecked(True)
        self.assertTrue(d.max_offset.isEnabled())
        self.assertEqual(d.settings().max_offset, 1.75)
        d.field.setCurrentIndex(d.field.findData('grid'))
        self.assertEqual(d.settings().field, 'grid')
        self.assertEqual(d.unit, 'lx')

    def test_paired_dark_metrics_and_geometry_clear_when_reconfiguring(self):
        d = self.dialog
        d.radius.setValue(4.)
        original = np.ones((12, 12))
        base = dict(uniformity=.5, cv=.4, p10=110., dark_mean=85., mean=180.)
        best = dict(uniformity=.65, cv=.3, p10=130., dark_mean=99., mean=171.)
        d.show_progress(dict(message='复核通过', finished=True, original=original, best=original,
                             base=base, metrics=best, coefficients=[.1, .1, .1, -.05, .03],
                             shape=dict(offset=[1.25, -.5], aspect=.625, angle=35.)))
        self.assertIn('cd/m²', d.caption.text())
        self.assertEqual([cell.text() for cell in d.cells[2][2:4]], ['130', '99'])
        self.assertEqual(d.cells[2][-1].text(), '95.00%')
        self.assertIn('(+1.250, -0.500)', d.hint.text())
        self.assertIn('4.000 × 2.500 mm', d.hint.text())
        self.assertIn('35.0°', d.hint.text())
        d.variant = object()
        d.save_button.setEnabled(True)
        d.dark_weight.setValue(0)
        self.assertFalse(d.save_button.isEnabled())
        self.assertIsNone(d.variant)
        self.assertEqual(d.cells[2][3].text(), '—')

    def editor(self):
        editor = self.dialog.create_contour_dialog()
        self.addCleanup(editor.deleteLater)
        return editor

    def run_fit(self, editor, outcome):
        with patch('contour_fit.fit_contour', side_effect=[outcome]) as fit:
            editor.fit_button.click()
            worker = editor.fit_worker
            self.assertFalse(editor.apply_button.isEnabled())
            self.assertFalse(editor.undo_button.isEnabled())
            self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            self.assertIsNone(editor.fit_worker)
            self.assertTrue(editor.fit_button.isEnabled())
            return fit.call_args.kwargs

    def test_fit_entire_face_uses_inherited_limits_and_preserves_undo(self):
        d = self.dialog
        d.outward.setValue(.75)
        d.inward.setValue(.2)
        d.wall.setValue(.8)
        editor = self.editor()
        self.assertEqual(editor.fit_scope.currentData(), 'face')
        self.assertFalse(editor.fit_scope.model().item(1).isEnabled())
        loop = np.array([[-4., -4.], [4., -4.], [4., 4.], [-4., 4.]])
        args = self.run_fit(editor, SimpleNamespace(points=loop, area_mm2=64., components=2, cuts=1))
        self.assertIs(args['parts'], d.args[1])
        self.assertEqual((args['index'], args['face'], args['contour']), (0, 7, ()))
        self.assertEqual((args['outward'], args['inward'], args['wall'], args['clearance']),
                         (.75, .2, .8, .2))
        np.testing.assert_allclose(editor.coordinates(), loop)
        self.assertIn('64 mm²', editor.status.text())
        self.assertIn('2 个可用区', editor.status.text())
        self.assertIn('1 条避让槽', editor.status.text())
        self.assertTrue(editor.export_button.isEnabled())
        self.assertTrue(editor.fit_scope.model().item(1).isEnabled())
        editor.undo_button.click()
        self.assertFalse(editor.closed or editor.points)

    def test_constrained_fit_receives_transformed_contour_and_failure_keeps_it(self):
        editor = self.editor()
        editor.replace([(-4., -4.), (4., -4.), (4., 4.), (-4., 4.)], True)
        editor.set_transform(1., 1., 50.)
        before = editor.coordinates()
        editor.fit_scope.setCurrentIndex(editor.fit_scope.findData('contour'))
        editor.clearance.setValue(0.)
        history = list(editor.history)
        args = self.run_fit(editor, ValueError('找不到可用区域。'))
        np.testing.assert_allclose(args['contour'], before)
        self.assertEqual(args['clearance'], 0.)
        np.testing.assert_allclose(editor.coordinates(), before)
        self.assertEqual(editor.history, history)
        self.assertIn('找不到可用区域', editor.status.text())
        self.assertTrue(editor.apply_button.isEnabled())
        smaller = np.array([[0, 0], [1, 0], [0, 1]])
        self.run_fit(editor, SimpleNamespace(points=smaller, area_mm2=.5, components=1, cuts=0))
        np.testing.assert_allclose(editor.coordinates(), smaller)
        editor.undo_button.click()
        np.testing.assert_allclose(editor.coordinates(), before)
        editor.clear_button.click()
        self.assertEqual(editor.fit_scope.currentData(), 'face')

    def test_closing_during_fit_discards_the_worker_result(self):
        editor = self.editor()
        editor.show()
        self.app.processEvents()
        started, release = Event(), Event()

        def fit(**params):
            started.set()
            release.wait(5)
            return SimpleNamespace(points=[[0, 0], [1, 0], [0, 1]], area_mm2=.5, components=1, cuts=0)

        with patch('contour_fit.fit_contour', side_effect=fit):
            editor.fit_button.click()
            worker = editor.fit_worker
            try:
                self.assertTrue(started.wait(3))
                editor.close()
                self.assertTrue(editor.isVisible())
            finally:
                release.set()
                self.assertTrue(worker.wait(5000))
            self.app.processEvents()
        self.assertFalse(editor.isVisible() or editor.points or editor.contour)
        self.assertIsNone(editor.fit_worker)

    def test_real_fitting_preview_is_only_valid_for_original_limits_and_coordinates(self):
        d = self.dialog
        d.region_type.setCurrentIndex(d.region_type.findData('contour'))
        editor = self.editor()
        editor.clearance.setValue(.45)
        editor.fit_button.click()
        self.assertTrue(editor.fit_worker.wait(10000))
        self.app.processEvents()
        self.assertTrue(editor.current_fit(), editor.status.text())
        self.assertEqual(len(editor.ax.images), 1)
        editor.du.setValue(.1)
        self.assertFalse(editor.current_fit())
        self.assertEqual(len(editor.ax.images), 0)
        editor.reset_transform()
        self.assertTrue(editor.current_fit())
        editor.apply_button.click()
        self.app.processEvents()
        with patch.object(d, 'create_contour_dialog', return_value=editor), \
                patch.object(editor, 'exec_', return_value=W.QDialog.Accepted):
            d.edit_contour()
        self.assertEqual(d.current_fit()[0]['clearance_mm'], .45)
        second = self.editor()
        self.assertEqual(second.clearance.value(), .45)
        self.assertTrue(second.current_fit())
        d.wall.setValue(.75)
        self.assertIsNone(d.current_fit())
        self.assertIn('重新拟合', d.limits.text())

    def test_click_to_close_and_reopen_or_redraw(self):
        editor = self.editor()
        editor.resize(770, 536)
        editor.show()
        self.app.processEvents()
        pts = [(-3., -2.), (4., -2.), (1., 0.), (2., 3.), (-3., 3.)]
        for point in pts + [pts[0]]:
            editor.canvas.draw()
            pixel = editor.ax.transData.transform(point)
            editor.click(MouseEvent('button_press_event', editor.canvas, *pixel, button=1))
        self.assertTrue(editor.closed)
        np.testing.assert_allclose(editor.coordinates(), pts, atol=1.e-10)
        editor.undo_button.click()
        self.assertFalse(editor.closed)
        editor.close_button.click()
        editor.clear_button.click()
        self.assertFalse(editor.apply_button.isEnabled())
        editor.undo_button.click()
        editor.apply_button.click()
        self.assertEqual(editor.result(), W.QDialog.Accepted)
        np.testing.assert_allclose(editor.contour, pts, atol=1.e-10)

    def test_import_center_transform_and_export_actual_coordinates(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, dest = folder / 'quad.txt', folder / 'shift.csv'
        source.write_text('20 18\n28 18\n28 22\n20 22\n', encoding='utf-8')
        editor = self.editor()
        with patch.object(W.QFileDialog, 'getOpenFileName', return_value=(str(source), '')):
            editor.import_file()
            self.assertTrue(editor.closed)
            editor.apply_button.click()
            self.assertFalse(editor.contour)
            self.assertNotEqual(editor.result(), W.QDialog.Accepted)
            editor.import_mode.setCurrentIndex(editor.import_mode.findData('center'))
            editor.import_file()
        editor.du.setValue(1.)
        editor.dv.setValue(-1.)
        editor.scale.setValue(50.)
        expected = [(-1., -2.), (3., -2.), (3., 0.), (-1., 0.)]
        with patch.object(W.QFileDialog, 'getSaveFileName', return_value=(str(dest), '')):
            editor.export_file()
        np.testing.assert_allclose(read_contour(dest), expected)
        editor.apply_button.click()
        np.testing.assert_allclose(editor.contour, expected)

    def test_drag_closed_vertex_after_positioning_then_undo(self):
        editor = self.editor()
        editor.show()
        self.app.processEvents()
        editor.replace([(-4, -4), (4, -4), (4, 4), (-4, 4)], True)
        editor.set_transform(1, 0, 50)
        before = editor.coordinates()

        def drag_vertex(target):
            editor.canvas.draw()
            for action, xy in [('button_press_event', before[0]), ('motion_notify_event', target),
                               ('button_release_event', target)]:
                px = editor.ax.transData.transform(xy)
                ev = MouseEvent(action, editor.canvas, *px, button=1)
                editor.canvas.callbacks.process(action, ev)

        drag_vertex((-3., -3.))
        np.testing.assert_allclose(editor.coordinates(), [(-3., -3.), *before[1:]], atol=1.e-10)
        editor.undo()
        self.assertEqual(editor.scale.value(), 50)
        np.testing.assert_allclose(editor.coordinates(), before)
        drag_vertex((4., 0.))
        np.testing.assert_allclose(editor.coordinates(), before)
        self.assertIn('自交', editor.status.text())

    def test_invalid_loop_is_editable_and_cannot_be_confirmed(self):
        editor = self.editor()
        for text in ('invalid', 'inf,0', '0,nan', '1e300,12'):
            editor.entry.setText(text)
            editor.add_button.click()
            self.assertFalse(editor.points)
        for text in ('-1,-1', '1，1', '1 -1', '-1 1'):
            editor.entry.setText(text)
            editor.add_button.click()
        editor.close_loop()
        self.assertFalse(editor.closed or editor.apply_button.isEnabled())
        editor.undo()
        editor.close_loop()
        self.assertTrue(editor.closed and editor.apply_button.isEnabled())

    def test_switching_regions_keeps_the_contour_and_resets_the_result(self):
        d = self.dialog
        d.region_type.setCurrentIndex(d.region_type.findData('contour'))
        self.assertFalse(d.run_button.isEnabled())
        with self.assertRaisesRegex(ValueError, '轮廓'):
            d.settings()
        with self.assertRaises(ValueError):
            d.set_contour([(0., 0.), (10., 0.), (1., 1.)])
        pts = ((-3., -2.), (3., -2.), (3., 2.), (-3., 2.))
        d.set_contour(pts)
        self.assertTrue(d.run_button.isEnabled())
        self.assertEqual(d.settings().contour, pts)
        self.assertAlmostEqual(d.settings().radius, np.hypot(3., 2.))
        field = np.ones((12, 12))
        stats = dict(uniformity=.6, cv=.2, p10=2., dark_mean=1., mean=3.)
        d.show_progress(dict(message='搜索', original=field, best=field, base=stats, metrics=stats,
                             coefficients=[.1, .2, .2, -.1, .1],
                             shape=dict(offset=[.5, .2], aspect=.6, angle=45.)))
        self.assertIn('轮廓 4 点', d.hint.text())
        self.assertIn('轴比 60.0%', d.hint.text())
        d.variant = object()
        d.region_type.setCurrentIndex(d.region_type.findData('ellipse'))
        self.assertFalse(d.settings().contour)
        self.assertIsNone(d.variant)
        d.region_type.setCurrentIndex(d.region_type.findData('contour'))
        self.assertEqual(d.settings().contour, pts)
