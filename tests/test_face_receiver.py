"""CAD face selection through the receiver dialog and native CPU transport."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5.QtWidgets import QApplication

from assembly import default_project, material, simulate
from transport_config import incident_faces
from transport_dialog import FaceReceiverDialog, TransportDialog

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class FaceReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # The two parts have the same nonconsecutive CAD IDs. Pick on part 1.
        self.parts = [_box('other', (5, 5, 1), (6, 6, 2)), _box('plate', (-2, -2, 1), (2, 2, 2))]
        self.cfg = default_project()
        self.cfg.update(axis='+Z', source=[.2, .1, 0.], detector=[0., 0., 10.],
                        materials=[material(p['name'], rho=0.) for p in self.parts])

    def pick(self, cfg, triangle):
        dialog = FaceReceiverDialog(cfg, self.parts, 1, triangle)
        self.addCleanup(dialog.close)
        return dialog

    def transport(self, cfg):
        dialog = TransportDialog(cfg, self.parts)
        self.addCleanup(dialog.close)
        return dialog

    def test_whole_face_unique_name_reselect_and_remove(self):
        first = self.pick(self.cfg, 0)
        np.testing.assert_array_equal(first.indices, [0, 1])
        self.assertEqual(first.spec, dict(part=1, id=4))
        self.assertTrue(first.flux.isChecked())
        name = first.values()['watch_faces'][0]['name']
        other = dict(part=0, id=4, name=name)
        cfg = dict(self.cfg, watch_faces=[other], incident_face=dict(part=0, id=7))
        original = deepcopy(cfg)
        updated = self.pick(cfg, 1).values()
        self.assertEqual(cfg, original)
        self.assertEqual(len(updated['watch_faces']), 2)
        self.assertIn(other, updated['watch_faces'])
        self.assertEqual(len({f['name'] for f in updated['watch_faces']}), 2)
        self.assertEqual(updated['incident_face'], original['incident_face'])
        self.assertEqual(updated['extra_incident_faces'], [first.spec])
        again = self.pick(updated, 0)
        self.assertEqual(again.values(), updated)
        again.flux.setChecked(False)
        self.assertEqual(incident_faces(again.values()), [original['incident_face'], first.spec])
        again.incident.setChecked(False)
        self.assertEqual(again.values(), original)
        self.assertEqual(len(updated['watch_faces']), 2)

    def test_side_and_axial_receivers_share_outside_screen_constraint(self):
        face = self.pick(self.cfg, 2)
        self.assertTrue(face.incident.isEnabled())
        self.assertTrue(face.incident.isChecked())
        cfg = face.values()
        self.assertEqual(cfg['incident_face'], dict(part=1, id=7))
        self.assertNotIn('incident_face', self.cfg)
        side = self.pick(cfg, 4)
        self.assertTrue(side.incident.isEnabled())
        self.assertTrue(side.incident.isChecked())
        self.assertTrue(self.pick(cfg, 0).incident.isChecked())
        flux_only = dict(self.cfg, watch_faces=[dict(part=1, id=7, name='top')])
        self.assertEqual(self.pick(flux_only, 2).values(), flux_only)
        self.assertEqual(incident_faces(side.values()), [cfg['incident_face'], dict(part=1, id=9)])
        for z in (2., 1.5):
            inside = dict(self.cfg, detector=[0., 0., z])
            for triangle in (2, 4):
                self.assertFalse(self.pick(inside, triangle).incident.isEnabled())
        again = self.pick(cfg, 3)
        self.assertTrue(again.incident.isChecked())
        again.incident.setChecked(False)
        self.assertNotIn('incident_face', again.values())

    def test_curved_and_sloped_faces_roundtrip_in_both_dialogs(self):
        # Cylindrical arc tessellated as one CAD face, alongside a single inclined plane.
        a = np.linspace(-np.pi / 3, np.pi / 3, 9)
        edge = np.column_stack((np.sin(a), np.zeros_like(a), np.cos(a) + 1))
        strip = np.array([[p, q, q + [0, 1, 0], p + [0, 1, 0]] for p, q in zip(edge, edge[1:])])
        mesh = strip[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3).astype(np.float32)
        self.parts[1].update(mesh=mesh, face_ids=np.array([19, 19] + [42]*(len(mesh)-2)))
        # Fourteen triangles need at least 4 × 4 cells. Flux is available either way.
        coarse = self.pick(dict(self.cfg, pixels=3), 7)
        self.assertFalse(coarse.incident.isEnabled())
        self.assertTrue(coarse.flux.isChecked())
        self.assertTrue(self.pick(dict(self.cfg, pixels=4), 7).incident.isChecked())
        for axis, outside, crossing in [('+Z', 3., 1.99), ('-Z', 1., 1.7)]:
            with self.subTest(axis=axis):
                cfg = dict(self.cfg, axis=axis, detector=[0., 0., outside])
                sloped = self.pick(cfg, 0)
                curved = self.pick(sloped.values(), 7)
                self.assertTrue(sloped.incident.isChecked())
                self.assertTrue(curved.incident.isChecked())
                np.testing.assert_array_equal(curved.indices, np.arange(2, len(mesh)))
                selected = curved.values()
                self.assertEqual(incident_faces(selected), [dict(part=1, id=19), dict(part=1, id=42)])
                table = self.transport(selected)
                self.assertEqual(table.values(), selected)
                for i in (0, 1):
                    self.assertIn('三维表面', table.incidents.cellWidget(i, 1).currentText())
                table.incidents.cellWidget(1, 2).click()
                self.assertEqual(incident_faces(table.values()), incident_faces(selected)[::-1])
                clipped = dict(cfg, detector=[0., 0., crossing])
                self.assertFalse(self.pick(clipped, 7).incident.isEnabled())
                self.assertNotIn(42, self.transport(clipped).incident_choices.get(1, {}))
                # An invalidated measurement can still be removed after moving the screen.
                repair = self.pick(dict(clipped, incident_face=curved.spec), 7)
                self.assertTrue(repair.incident.isEnabled())
                repair.incident.setChecked(False)
                self.assertEqual(repair.values(), clipped)

    def test_unbinding_primary_promotes_next_without_changing_other_measurements(self):
        front, back = dict(part=1, id=4, name='Front'), dict(part=1, id=7, name='Back')
        cfg = dict(self.cfg, incident_face=front, extra_incident_faces=[back])
        dialog = self.pick(cfg, 0)
        self.assertTrue(dialog.incident.isChecked())
        self.assertFalse(dialog.flux.isChecked())
        self.assertEqual(self.pick(cfg, 2).values(), cfg)
        dialog.incident.setChecked(False)
        self.assertEqual(dialog.values(), dict(self.cfg, incident_face=back))
        self.assertEqual(incident_faces(cfg), [front, back])

    def test_negative_axis_choices_exclude_coplanar_screen(self):
        cfg = dict(self.cfg, axis='-Z', source=[0., 0., 3.], detector=[0., 0., 1.])
        dialog = self.transport(cfg)
        dialog.add_incident.click()
        face = dialog.incidents.cellWidget(0, 1)
        self.assertEqual([face.itemData(i) for i in range(face.count())], [7])

    def test_table_add_edit_promote_remove_and_keep_flux_and_auxiliary_screen(self):
        first, roi = dict(part=0, id=4, name='Old name'), dict(part=1, id=7)
        cfg = dict(self.cfg, incident_face=first, roi_mode='face', roi_face=dict(roi, sight={}),
                   watch_faces=[dict(first, name='front')],
                   aux_screen=dict(name='aux', center=[0., 0., 12.], width=10.))
        dialog = self.transport(cfg)
        self.assertEqual(dialog.values(), cfg)
        rows = dialog.incidents
        dialog.copy_roi.click()
        dialog.copy_roi.click()  # Duplicates are not appended.
        self.assertEqual(incident_faces(dialog.values()), [first, roi])
        dialog.add_incident.click()
        self.assertEqual(rows.rowCount(), 3)
        part, face = rows.cellWidget(2, 0), rows.cellWidget(2, 1)
        part.setCurrentIndex(part.findData(1))
        self.assertGreaterEqual(face.findData(9), 0)
        self.assertIn('三维表面', face.itemText(face.findData(9)))
        self.assertIn('主屏投影', face.itemText(face.findData(7)))
        face.setCurrentIndex(face.findData(7))
        with self.assertRaises(ValueError):
            dialog.values()
        face.setCurrentIndex(face.findData(4))
        rows.cellWidget(1, 2).click()  # Make the ROI the primary face.
        self.assertEqual(incident_faces(dialog.values()), [roi, first, dict(part=1, id=4)])
        rows.cellWidget(0, 3).click()
        rows.cellWidget(1, 3).click()
        self.assertEqual(dialog.values(), cfg)
        rows.cellWidget(0, 3).click()
        remaining = dialog.values()
        self.assertNotIn('incident_face', remaining)
        self.assertNotIn('extra_incident_faces', remaining)
        self.assertEqual(remaining['watch_faces'], cfg['watch_faces'])
        self.assertEqual(remaining['aux_screen'], cfg['aux_screen'])

    def test_pixel_limit_blocks_only_new_illuminance_bindings(self):
        self.parts.append(_box('third', (-6, -6, 1), (-5, -5, 2)))
        faces = [dict(part=i, id=fid) for i in (0, 2) for fid in (4, 7)]
        cfg = dict(self.cfg, pixels=2048, materials=[*self.cfg['materials'], material('third')],
                   incident_face=faces[0], extra_incident_faces=faces[1:])
        dialog = self.pick(cfg, 0)
        self.assertFalse(dialog.incident.isEnabled())
        self.assertTrue(dialog.flux.isChecked())
        self.assertEqual(incident_faces(dialog.values()), faces)
        table = self.transport(cfg)
        self.assertFalse(table.add_incident.isEnabled())
        table.incidents.cellWidget(0, 3).click()
        self.assertTrue(table.add_incident.isEnabled())
        self.assertEqual(incident_faces(table.values()), faces[1:])

    def test_ignored_missing_or_patched_face_rejected(self):
        with self.assertRaises(ValueError):
            self.pick(dict(self.cfg, materials=[material('other'), material('plate', 'ignore')]), 0)
        ids = self.parts[1].pop('face_ids')
        with self.assertRaises(ValueError):
            self.pick(self.cfg, 0)
        ids[-1] = -1
        self.parts[1].update(face_ids=ids, patched=1)
        with self.assertRaises(ValueError):
            self.pick(self.cfg, len(ids)-1)

    def test_cpu_beam_scores_only_illuminated_face(self):
        # The +Z beam hits triangle 1, the other half of the selected face.
        front = self.pick(self.cfg, 0)
        front.incident.setChecked(True)
        cfg = self.pick(front.values(), 2).values()
        names = {f['id']: f['name'] for f in cfg['watch_faces']}
        with tempfile.TemporaryDirectory() as folder:
            beam = Path(folder) / 'beam.csv'
            beam.write_text('x,y,z,dx,dy,dz,weight\n0,0,0,0,0,1,1\n', encoding='utf8')
            cfg.update(backend='cpu', cpu_threads=1, source_mode='rays', ray_csv=str(beam),
                       ray_flux_lm=1., mcd=[100, 0, 0], width=20., roi=8., pixels=21, rays=256)
            result = simulate(cfg, parts=self.parts)
        self.assertEqual(result['compute_backend'], 'cpu')
        for key in ('receiver_flux', 'receiver_absorbed'):
            self.assertAlmostEqual(result[key][names[4]], 1.)
            self.assertEqual(result[key][names[7]], 0.)
        np.testing.assert_allclose(result['incident_fluxes'], [1., 0.])
        self.assertEqual(result['incident_grids'].shape, (2, 21, 21))
        self.assertFalse(result['incident_grids'][1].any())
        self.assertAlmostEqual(result['incident_flux'], 1.)
