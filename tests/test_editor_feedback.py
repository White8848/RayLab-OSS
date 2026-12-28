"""Workbench controls should describe the inputs actually used by the solver."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import PyQt5
from PyQt5.QtTest import QTest

import assembly
from assembly_gpu import material_buffer
from assembly_studio import MainWindow
from materials_dialog import PUBLIC
from project_templates import create_project
from source_dialog import SourceDialog
from ui_kit import Qt, W


class EditorFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = create_project(directory=self.root)
        self.w = MainWindow()
        self.enterContext(patch.object(self.w, 'confirm', return_value=True))
        self.enterContext(patch.object(self.w, 'store_layout'))
        self.addCleanup(self.w.deleteLater)
        self.addCleanup(self.w.close)

    def load(self):
        w = self.w
        w.assign(SimpleNamespace(task='import', path=self.cfg['cache'], cfg=self.cfg,
                                 parts=assembly.get_parts(self.cfg), result=None))
        w.busy(False)
        w.refresh()
        return w

    def test_spectral_lock_and_undo_affect_only_one_optical_property(self):
        self.cfg['materials'][0].update(deepcopy(PUBLIC['PMMA · 三菱']))
        w = self.load()
        old = deepcopy(w.project)
        self.assertFalse(w.fields['ior'].isEnabled())
        self.assertFalse(w.fields['mu_a'].isEnabled())
        row, summary, details = w.spectral_rows['ior']
        self.assertFalse(row.isHidden())
        self.assertIn('通用值未使用', summary.text())
        self.assertIn('1.49086', details.text())
        w.clear_spectral_buttons['ior'].click()
        self.assertTrue(w.fields['ior'].isEnabled())
        self.assertTrue(row.isHidden())
        self.assertFalse(w.fields['mu_a'].isEnabled())
        w.set_field('ior', 1.8)
        for i in range(3):
            before = material_buffer(old['materials'], i)[0]
            after = material_buffer(w.project['materials'], i)[0]
            self.assertEqual(after[3], 1.8)
            self.assertEqual(after[4], before[4])
        w.history(-1)
        w.history(-1)
        self.assertEqual(w.project, old)
        self.assertFalse(w.fields['ior'].isEnabled())

    def test_partial_override_and_channel_specific_scattering(self):
        self.cfg['materials'][0].update(mu_s=2., spectral={'B': dict(loading=0.), 'R': dict(ior=1.6)})
        w = self.load()
        self.assertTrue(w.fields['ior'].isEnabled())
        self.assertIn('GB 用通用值', w.spectral_rows['ior'][1].text())
        self.assertIn('B 0', w.effective.text())
        w.set_field('ior', 1.7)
        self.assertEqual([material_buffer(w.project['materials'], i)[0, 3] for i in range(3)],
                         [1.6, 1.7, 1.7])
        w.clear_spectral_buttons['ior'].click()
        w.clear_spectral_buttons['loading'].click()
        self.assertNotIn('spectral', w.project['materials'][0])

    def test_legacy_sampling_defaults_and_optional_bounds(self):
        w = self.load()
        # Importing a project without auto_* keys must not change the file.
        self.assertFalse(any(key.startswith('auto_') for key in w.project))
        w.set_field('auto_mode', 'adaptive')
        self.assertEqual(w.project['auto_batch'], 500_000)
        self.assertIn('每批 1,500,000', w.total_rays.text())
        self.assertIn('最少 12,000,000', w.total_rays.text())
        self.assertIn('最多 36,000,000', w.total_rays.text())
        w.history(-1)
        self.assertEqual(w.project, self.cfg)
        # Older fixed projects may already store bounds for a later switch.
        self.cfg.update(auto_mode='fixed', auto_min=17, auto_max=40)
        self.load()
        self.assertIn('共 1,500,000', w.total_rays.text())
        w.set_field('auto_mode', 'adaptive')
        self.assertEqual((w.project['auto_min'], w.project['auto_max']), (17, 40))
        self.assertIn('最少 25,500,000', w.total_rays.text())
        self.assertIn('最多 60,000,000', w.total_rays.text())

    def test_valid_batch_range_round_trip_through_fixed_save(self):
        w = self.load()
        w.set_field('auto_mode', 'adaptive')
        initial = deepcopy(w.project)
        w.set_field('auto_min', 25)
        self.assertEqual(w.project['auto_max'], 25)
        self.assertEqual(w.fields['auto_max'].value(), 25)
        self.assertIn('最多批次', w.batch_adjustment.text())
        w.history(-1)
        self.assertEqual(w.project, initial)
        w.history(1)
        w.set_field('auto_max', 12)
        self.assertEqual(w.fields['auto_min'].value(), 12)
        w.set_field('auto_mode', 'fixed')
        self.assertTrue(w.batch_adjustment.isHidden())
        path = self.root / 'fixed.json'
        with patch.object(W.QFileDialog, 'getSaveFileName', return_value=(str(path), '')), \
                patch.object(w, 'error') as error:
            self.assertTrue(w.save_project())
            error.assert_not_called()
        saved = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual((saved['auto_mode'], saved['auto_min'], saved['auto_max']), ('fixed', 12, 12))

    def test_array_and_trace_editors_share_active_sampling_budget(self):
        self.cfg.update(rays=20_000, auto_mode='adaptive', auto_batch=10_000, auto_min=8, auto_max=24)
        w = self.load()
        d = SourceDialog(w.project, w)
        self.addCleanup(d.deleteLater)
        for label in (d.totals, w.total_rays):
            self.assertIn('每批 30,000', label.text())
            self.assertIn('最少 240,000', label.text())
            self.assertIn('最多 720,000', label.text())
            self.assertNotIn('60,000', label.text())
        d.duplicate()
        self.assertIn('最多 1,440,000', d.totals.text())
        self.assertIn('最多 720,000', w.total_rays.text())
        w.set_field('auto_mode', 'fixed')
        self.assertIn('共 60,000', w.total_rays.text())
        fixed = SourceDialog(w.project, w)
        self.addCleanup(fixed.deleteLater)
        self.assertIn('共 60,000', fixed.totals.text())

    def test_pause_first_lamp_in_array_then_enable_in_sidebar(self):
        self.cfg.update(mcd=[40., 80., 0.])
        w = self.load()
        w.show_properties(1)
        w.show()
        self.app.processEvents()

        def disable(d):
            d.table.item(0, 0).setCheckState(Qt.Unchecked)
            d.apply.click()
            return d.result()

        with patch.object(SourceDialog, 'exec_', new=disable):
            w.configure_sources()
        self.assertFalse(w.first_lamp_enabled.isChecked())
        self.assertTrue(all(not check.isEnabled() and check.text() == '暂停' for check in w.channel_checks))
        self.assertFalse(w.fields['mcd0'].isEnabled())
        self.assertIn('0 lm', w.source_flux.text())
        QTest.mouseClick(w.first_lamp_enabled, Qt.LeftButton)
        self.assertTrue(w.project.get('enabled', True))
        self.assertTrue(w.fields['mcd0'].isEnabled())
        self.assertEqual(w.project['mcd'], [40., 80., 0.])
        self.assertEqual([check.isChecked() for check in w.channel_checks], [True, True, False])
        self.assertIn('2 个通道', w.total_rays.text())
        w.history(-1)
        self.assertFalse(w.first_lamp_enabled.isChecked())

    def test_single_lamp_moves_before_tracing(self):
        w = self.load()
        w.show_properties(1)
        w.show()
        self.app.processEvents()
        self.assertTrue(w.view.editing_source)
        self.assertEqual(w.view.ray_count, 0)
        initial = w.view.grab().toImage()
        w.set_field('source0', 3.)
        self.assertNotEqual(w.view.grab().toImage(), initial)
        w.history(-1)
        self.assertEqual(w.view.grab().toImage(), initial)


if __name__ == '__main__':
    unittest.main()
