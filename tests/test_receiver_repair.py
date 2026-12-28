"""Receiver edits retain the true CAD identity and allow explicit screen repair."""
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import PyQt5
from PyQt5.QtWidgets import QApplication

from assembly import default_project, material, validate
from transport_config import (
    check_transport, incident_faces, move_screen_outside, screen_clearance, screen_conflict,
    set_incident_faces, watch_name,
)
from transport_dialog import FaceReceiverDialog, TransportDialog

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class ReceiverRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.parts = [_box('same', (-1, -1, 1), (1, 1, 2)), _box('same', (-1, -1, 3), (1, 1, 4))]
        self.cfg = dict(default_project(), axis='+Z', detector=[0., 0., 5.],
                        materials=[material('same'), material('same')])

    def table(self, cfg):
        d = TransportDialog(cfg, self.parts)
        self.addCleanup(d.close)
        return d

    def pick(self, cfg, part, triangle):
        d = FaceReceiverDialog(cfg, self.parts, part, triangle)
        self.addCleanup(d.close)
        return d

    def test_auto_name_tracks_part_and_face_without_renaming_custom_rows(self):
        cfg = self.pick(self.cfg, 0, 0).values()
        cfg['watch_faces'].append(dict(part=1, id=9, name='顶面校验点'))
        cfg['aux_screen'] = dict(name=watch_name(1, 7), center=[0., 0., 6.], width=1.)
        d = self.table(cfg)
        name, part, face = [d.watch.cellWidget(0, j) for j in range(3)]
        part.setCurrentIndex(part.findData(1))
        self.assertEqual(name.text(), watch_name(1, 4))
        face.setCurrentIndex(face.findData(7))
        self.assertEqual(name.text(), watch_name(1, 7) + ' (2)')
        other = d.watch.cellWidget(1, 2)
        other.setCurrentIndex(other.findData(12))
        updated = d.values()
        self.assertEqual(updated['watch_faces'][1], dict(part=1, id=12, name='顶面校验点'))
        self.assertEqual(cfg['watch_faces'][0], dict(part=0, id=4, name=watch_name(0, 4)))
        reopened = self.table(updated)
        face = reopened.watch.cellWidget(0, 2)
        face.setCurrentIndex(face.findData(18))
        self.assertEqual(reopened.values()['watch_faces'][0]['name'], watch_name(1, 18))

    def test_new_watch_name_stops_following_after_manual_edit(self):
        d = self.table(self.cfg)
        d.add_watch.click()
        name, face = d.watch.cellWidget(0, 0), d.watch.cellWidget(0, 2)
        self.assertEqual(name.text(), watch_name(0, 4))
        name.setText('试件 A')
        face.setCurrentIndex(face.findData(7))
        self.assertEqual(d.values()['watch_faces'], [dict(part=0, id=7, name='试件 A')])

    def test_removal_can_proceed_one_face_at_a_time_without_weakening_validation(self):
        self.cfg['detector'][2] = 1.5
        faces = [dict(part=0, id=7), dict(part=1, id=4), dict(part=1, id=7)]
        set_incident_faces(self.cfg, faces)
        d = self.pick(self.cfg, 0, 2)
        d.incident.setChecked(False)
        after = d.values()
        self.assertEqual(incident_faces(after), faces[1:])
        self.assertEqual(after['detector'], self.cfg['detector'])
        with self.assertRaisesRegex(ValueError, '主出射屏'):
            validate(after, self.parts)
        table = self.table(after)
        table.incidents.cellWidget(0, 3).click()
        partial = table.values()
        self.assertEqual(incident_faces(partial), faces[2:])
        with self.assertRaises(ValueError):
            check_transport(partial, self.parts)
        table.incidents.cellWidget(0, 3).click()
        check_transport(table.values(), self.parts)
        self.assertEqual(incident_faces(self.cfg), faces)

    def test_screen_repair_respects_axis_and_preserves_other_coordinates(self):
        faces = [dict(part=0, id=7), dict(part=1, id=9)]
        for axis, center, target in [('+Z', 1.5, 4.01), ('-Z', 3.5, 1.99)]:
            with self.subTest(axis=axis):
                cfg = dict(self.cfg, axis=axis, detector=[.1, .2, center],
                           aux_screen=dict(name='外屏', center=[.4, .5, center], width=9.))
                set_incident_faces(cfg, faces)
                original = deepcopy(cfg)
                conflict = screen_clearance(cfg, self.parts)
                self.assertEqual(conflict.faces, ((0, 7), (1, 9)))
                self.assertIn('零件 1 · 面 9', conflict.details)
                self.assertIn('辅助屏', conflict.message)
                self.assertEqual(conflict.target, target)
                updated = dict(cfg)
                move_screen_outside(updated, conflict)
                self.assertEqual(cfg, original)
                self.assertIsNone(screen_conflict(updated, self.parts))
                self.assertEqual(updated['detector'], [.1, .2, target])
                self.assertEqual(updated['aux_screen']['center'], [.4, .5, target])
                check_transport(updated, self.parts)

    def test_first_pick_suggests_repair_without_moving_until_confirmed(self):
        self.cfg['detector'][2] = 1.5
        self.assertIsNone(screen_clearance(self.cfg, []))
        self.assertIsNone(screen_conflict(self.cfg, self.parts))
        self.assertEqual(screen_clearance(self.cfg, self.parts).target, 4.01)
        self.cfg['materials'][1]['kind'] = 'ignore'
        self.assertEqual(screen_clearance(self.cfg, self.parts).target, 2.01)
        original = deepcopy(self.cfg)
        d = self.pick(self.cfg, 0, 2)
        self.assertFalse(d.incident.isEnabled())
        self.assertFalse(d.move_screen.isHidden())
        d.move_screen.click()
        self.assertTrue(d.incident.isEnabled())
        self.assertTrue(d.incident.isChecked())
        self.assertEqual(d.values()['detector'][2], 2.01)
        d.reject()
        self.assertEqual(self.cfg, original)

    def test_stepping_through_a_conflict_does_not_allow_duplicate_names(self):
        self.cfg['detector'][2] = 1.5
        set_incident_faces(self.cfg, [dict(part=0, id=7), dict(part=1, id=9)])
        d = self.table(self.cfg)
        d.incidents.cellWidget(0, 3).click()
        d.add_watch.click()
        d.add_watch.click()
        d.watch.cellWidget(1, 0).setText(d.watch.cellWidget(0, 0).text())
        with self.assertRaisesRegex(ValueError, '唯一'):
            d.values()
