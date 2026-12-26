"""Drive the assembly context menus without a display or modal dialogs."""
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5 import QtCore as C, QtWidgets as W

from assembly import default_project, material
from assembly_studio import MainWindow

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class ContextMenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.window = w = MainWindow()
        self.enterContext(patch.object(w, 'confirm', return_value=True))
        self.enterContext(patch.object(w, 'store_layout'))
        self.addCleanup(w.close)
        parts = [_box('left', (-3, 0, 0), (-1, 1, 1)), _box('right', (1, 0, 0), (3, 1, 1))]
        cfg = default_project()
        cfg.update(materials=[material(p['name']) for p in parts], cutoff=1e-8, exponent=1.)
        w.assign(SimpleNamespace(task='import', cfg=cfg, parts=parts, path='pair.step', result=None))
        w.busy(False)
        self.edits = []

        def capture(purpose, triangle=None, part=None):
            self.edits.append((purpose, w.selection if part is None else part, triangle, w.view._marked.any()))

        self.enterContext(patch.object(w, 'edit_optics', new=capture))

    def menu(self, part, triangle=-1, choose=None, *, tree=False):
        w = self.window
        actions = {}
        self.highlight = None

        def popup(menu, *args):
            self.highlight = np.flatnonzero(w.view._marked).tolist()
            items = {a.text(): a for a in menu.actions() if not a.isSeparator()}
            actions.update({text: action.isEnabled() for text, action in items.items()})
            return items.get(choose) if actions.get(choose) else None

        with patch.object(W.QMenu, 'exec_', new=popup):
            if tree:
                with patch.object(w.tree, 'itemAt', return_value=w.part_items[part]):
                    w.tree_menu(C.QPoint(10, 10))
            else:
                w.view.contextRequested.emit(part, triangle, C.QPoint(400, 300))
        if choose:
            self.assertTrue(actions.get(choose), actions)
        self.assertFalse(w.view._marked.any())
        return actions

    def test_face_actions_use_clicked_part_and_clear_highlight_before_edit(self):
        w = self.window
        self.assertEqual(w.selection, 0)
        self.menu(1, 3, '设为面接收器…')
        self.assertEqual(w.selection, 1)
        self.assertIs(w.tree.currentItem(), w.part_items[1])
        # Both triangles of CAD face 7, offset by the first part's 12 triangles.
        self.assertEqual(self.highlight, [14, 15])
        self.assertEqual(self.edits, [('face_receiver', 1, 3, False)])
        w.project['watch_faces'] = [dict(part=1, id=7, name='top')]
        self.menu(1, 2, '编辑面接收器…')
        self.assertEqual(self.edits[-1], ('face_receiver', 1, 2, False))
        self.menu(0, 1, '编辑该面属性…')
        self.assertEqual(self.edits[-1], ('surface', 0, 1, False))

    def test_cancel_blank_and_cut_do_not_reuse_a_face(self):
        w = self.window
        self.menu(1, 3)
        self.assertEqual(self.highlight, [14, 15])
        self.assertEqual(w.project, w.saved)
        self.assertTrue(w.view.visible.all())
        for part in (-1, 1):
            items = self.menu(part)
            self.assertNotIn('设为面接收器…', items)
            self.assertNotIn('编辑该面属性…', items)
            self.assertEqual(self.highlight, [])
            self.assertEqual(w.selection, 1)
        self.assertEqual(self.edits, [])
        w.view.zoom = 2.
        self.menu(-1, choose='适配窗口')
        self.assertEqual(w.view.zoom, 1.)

    def test_unavailable_face_receiver_is_disabled(self):
        self.window.project['materials'][0]['kind'] = 'ignore'
        self.window.parts[1].pop('face_ids')
        for part, reason in [(0, '零件已忽略'), (1, '无 CAD 面号')]:
            items = self.menu(part, 1)
            self.assertIs(items.get(f'面接收器（{reason}）'), False)
            self.assertNotIn('设为面接收器…', items)
            self.assertNotIn('曲面自动优化…', items)
        self.assertEqual(self.edits, [])

    def test_optimizing_a_face_does_not_reassign_receiver_selection(self):
        w = self.window
        with patch.object(w, 'optimize_face') as show:
            self.menu(1, 3, '曲面自动优化…')
            show.assert_called_once_with(1, 3)
            show.reset_mock()
            w.start_optimization_pick()
            self.assertIn('优化', w.view_info.text())
            w.view.receiverPicked.emit(0, 2)
            show.assert_called_once_with(0, 2)
            self.assertFalse(w.view.receiver_mode)
            w.start_optimization_pick()
            w.cancel_pick.activated.emit()
            self.assertFalse(w.picking_optimization)
            w._start_receiver_pick()
            w.view.receiverPicked.emit(1, 3)
            self.assertEqual(self.edits, [('face_receiver', 1, 3, False)])
            self.assertEqual(show.call_count, 1)

    def test_stopping_a_search_discards_even_a_late_result(self):
        from plane_dialog import PlaneDialog
        w = self.window
        dialog = PlaneDialog(w.project, w.parts, 0, 7, w)
        self.addCleanup(dialog.deleteLater)
        started, release = Event(), Event()

        def search(*args, cancelled, **kwargs):
            started.set()
            release.wait(5)
            return ('completed', cancelled())

        with patch('plane_dialog.optimize', side_effect=search):
            dialog.start()
            job = dialog.worker
            try:
                self.assertTrue(started.wait(3))
                dialog.reject()
                self.assertFalse(dialog.run_button.isEnabled())
            finally:
                release.set()
                self.assertTrue(job.wait(5000))
            self.assertEqual(job.result, ('completed', True))
            self.app.processEvents()
            self.assertIsNone(dialog.worker)
            self.assertIsNone(dialog.variant)
            self.assertFalse(dialog.save_button.isEnabled())
            self.assertTrue(dialog.run_button.isEnabled())
            self.assertIn('已停止', dialog.status.text())

    def test_busy_blocks_menu_and_selection(self):
        with patch.object(self.window, 'worker', object()):
            self.assertEqual(self.menu(1, 3), {})
            self.assertEqual(self.menu(1, tree=True), {})
        self.assertEqual(self.window.selection, 0)

    def test_tree_can_start_explicit_pick_and_right_click_exits_pick_mode(self):
        w = self.window
        self.menu(1, choose='在模型上选接收面…', tree=True)
        self.assertTrue(w.view.receiver_mode)
        self.assertEqual(w.pages.currentIndex(), 0)
        self.assertEqual(w.selection, 1)
        self.menu(0, 1)
        self.assertFalse(w.view.receiver_mode)
        self.assertEqual(w.selection, 0)
        self.assertFalse(self.edits)

    def test_filtered_part_can_be_isolated_without_expanding_inspector(self):
        w = self.window
        w.search.setText('left')
        w.right.hide()
        self.assertTrue(w.part_items[1].isHidden())
        self.menu(1, 3, '单独显示')
        self.assertTrue(w.right.isHidden())
        self.assertEqual(w.search.text(), 'left')
        self.assertEqual(w.selection, 1)
        np.testing.assert_array_equal(w.view.visible, [False, True])

    def test_tree_and_view_share_visibility_controls(self):
        v = self.window.view
        self.menu(1, choose='隐藏零件', tree=True)
        np.testing.assert_array_equal(v.visible, [True, False])
        self.menu(1, choose='显示零件', tree=True)
        self.assertTrue(v.visible.all())
        self.menu(0, choose='单独显示', tree=True)
        np.testing.assert_array_equal(v.visible, [True, False])
        self.menu(-1, choose='显示全部')
        self.assertTrue(v.visible.all())
