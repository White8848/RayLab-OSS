"""Receiver selection, project identity, and atomic multi-face edits."""
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5 import QtWidgets as W

from assembly import default_project, material
from assembly_studio import MainWindow
from materials_dialog import MaterialDialog
from transport_config import incident_faces, watch_name
from transport_dialog import FaceReceiverDialog

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class BatchPickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.w = MainWindow()
        self.enterContext(patch.object(self.w, 'store_layout'))
        self.enterContext(patch.object(self.w, 'confirm', return_value=True))
        self.addCleanup(self.w.close)
        self.addCleanup(self.w._cancel_receiver_pick)
        self.parts = [_box('shared', (-3, 0, 1), (-2, 1, 2)),
                      _box('shared', (1, 0, 1), (4, 3, 3))]

    def load(self, **options):
        w = self.w
        cfg = default_project()
        cfg.update(materials=[material('shared'), material('shared')], axis='+Z',
                   detector=[0., 0., 10.], cutoff=1e-8, exponent=1.)
        cfg.update(options)
        w.assign(SimpleNamespace(task='import', cfg=cfg, parts=self.parts, path='pair.step', result=None))
        w.busy(False)
        w.show_properties(2)
        return w

    def answer(self, text):
        # Exercise the actual buttons without relying on native modal focus
        # or a zero-delay timer while running offscreen on Windows.
        def click(dialog):
            for button in dialog.buttons():
                if button.text() == text:
                    button.click()
                    break
            return dialog.result()
        return patch.object(W.QMessageBox, 'exec_', new=click)

    def test_single_pick_keeps_correct_material_target_for_same_named_parts(self):
        w = self.load()
        w.search.setText('#0')
        self.assertTrue(w.part_items[1].isHidden())
        w.pick_receiver.click()
        with patch.object(FaceReceiverDialog, 'exec_', return_value=W.QDialog.Accepted):
            w.view.receiverPicked.emit(1, 3)
        self.assertEqual(w.project['incident_face'], dict(part=1, id=7))
        self.assertEqual(w.page_stack.currentIndex(), 2)
        self.assertIs(w.tree.currentItem(), w.part_items[1])
        self.assertFalse(w.part_items[1].isHidden())
        self.assertIn('#1', w.part_name.text())
        self.assertEqual(w.view.selected, 1)

        def apply(dialog):
            self.assertEqual(dialog.part_index, 1)
            self.assertTrue(any('应用到' in v.text() and '#1' in v.text()
                                for v in dialog.findChildren(W.QLabel)))
            dialog.tree.setCurrentItem(dialog.items['preset', 'PMMA · 透明'])
            return W.QDialog.Accepted

        with patch.object(MaterialDialog, 'exec_', new=apply), patch.object(w, 'error') as error:
            w.configure_material()
            error.assert_not_called()
        self.assertEqual([m['kind'] for m in w.project['materials']], ['opaque', 'glass'])

    def test_toggle_whole_faces_across_parts_and_undo_as_one_edit(self):
        w = self.load()
        original = deepcopy(w.project)
        w.batch_pick.click()
        pick = w.view.receiverPicked.emit
        pick(1, 3)
        pick(0, 3)
        np.testing.assert_array_equal(np.flatnonzero(w.view._marked), [2, 3, 14, 15])
        pick(1, 2)  # Different triangle on the same CAD face.
        np.testing.assert_array_equal(np.flatnonzero(w.view._marked), [2, 3])
        pick(1, 4)
        pick(1, 6)
        w.batch_back.click()
        self.assertEqual(list(w.batch_faces), [(0, 7), (1, 9)])
        self.assertIn('已选 2', w.view_info.text())
        self.assertEqual(w.project, original)
        self.assertFalse(w.undo_stack)
        w.batch_apply.click()
        self.assertFalse(w.view._marked.any())
        self.assertFalse(w.view.receiver_mode)
        self.assertEqual(w.selection, 1)
        self.assertEqual(incident_faces(w.project), [dict(part=0, id=7), dict(part=1, id=9)])
        self.assertEqual([f['id'] for f in w.project['watch_faces']], [7, 9])
        after = deepcopy(w.project)
        self.assertEqual(len(w.undo_stack), 1)
        w.history(-1)
        self.assertEqual(w.project, original)
        w.history(1)
        self.assertEqual(w.project, after)

    def test_partial_existing_bindings_and_name_collisions(self):
        original = dict(part=1, id=7, name='Primary')
        monitor = dict(part=0, id=4, name=watch_name(1, 7))
        w = self.load(incident_face=original, watch_faces=[monitor])
        for _ in range(2):
            w.batch_pick.click()
            w.view.receiverPicked.emit(0, 0)
            w.view.receiverPicked.emit(1, 2)
            w.batch_apply.click()
            self.assertEqual(incident_faces(w.project), [original, dict(part=0, id=4)])
            watched = w.project['watch_faces']
            self.assertEqual(watched[0], monitor)
            self.assertEqual(len(watched), 2)
            self.assertNotEqual(watched[0]['name'], watched[1]['name'])
        self.assertEqual(len(w.undo_stack), 1)

    def test_conflict_stays_pending_until_explicit_repair(self):
        w = self.load(detector=[0., 0., 1.5])
        original = deepcopy(w.project)
        w.batch_pick.click()
        w.view.receiverPicked.emit(1, 2)
        w.view.receiverPicked.emit(0, 2)
        with self.answer('返回选面'):
            w.batch_apply.click()
        self.assertEqual(w.project, original)
        self.assertEqual(len(w.batch_faces), 2)
        with self.answer('外移主屏并应用'):
            w.batch_apply.click()
        self.assertGreater(w.project['detector'][2], 3.)
        self.assertEqual(len(incident_faces(w.project)), 2)
        w.history(-1)
        self.assertEqual(w.project, original)

    def test_no_partial_commit_on_invalid_selection_or_limit(self):
        self.parts[0]['face_ids'][0] = -1
        w = self.load(pixels=2048)
        w.batch_pick.click()
        w.view.receiverPicked.emit(0, 0)
        self.assertFalse(w.batch_apply.isEnabled())
        self.assertIn('修补', w.batch_warning.text())
        for triangle in range(0, 10, 2):
            w.view.receiverPicked.emit(1, triangle)
        w.batch_apply.click()
        self.assertEqual(w.project, w.saved)
        self.assertIn('最多支持 4', w.batch_warning.text())
        self.assertEqual(len(w.batch_faces), 5)
        w.batch_incident.click()
        w.batch_flux.click()
        self.assertFalse(w.batch_apply.isEnabled())
        w.batch_flux.click()
        w.batch_apply.click()
        self.assertFalse(incident_faces(w.project))
        self.assertEqual(len(w.project['watch_faces']), 5)

    def test_other_pages_pause_selection_and_escape_discards_only_pending(self):
        w = self.load()
        w.batch_pick.click()
        w.view.receiverPicked.emit(1, 3)
        w.pages.setCurrentIndex(1)
        self.assertFalse(w.view.receiver_mode)
        w.pages.setCurrentIndex(0)
        self.assertTrue(w.view.receiver_mode)
        w.show_properties(1)
        self.assertFalse(w.view.receiver_mode)
        w.show_properties(2)
        self.assertTrue(w.view.receiver_mode)
        np.testing.assert_array_equal(np.flatnonzero(w.view._marked), [14, 15])
        w.cancel_pick.activated.emit()
        self.assertFalse(w.batch_faces)
        self.assertFalse(w.view.receiver_mode)
        self.assertFalse(w.view._marked.any())
        self.assertEqual(w.project, w.saved)

    def test_run_and_save_cannot_silently_drop_a_pending_batch(self):
        w = self.load()
        w.batch_pick.click()
        w.view.receiverPicked.emit(0, 2)

        with self.answer('继续选面'):
            self.assertFalse(w.save_project())
        self.assertEqual(len(w.batch_faces), 1)
        with patch.object(w, 'launch') as launch, self.answer('应用所选'):
            w.start()
            launch.assert_called_once_with('simulate', w.project)
        self.assertEqual(w.project['incident_face'], dict(part=0, id=7))
