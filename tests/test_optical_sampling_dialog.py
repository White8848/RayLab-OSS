"""Channel previews are local drafts, including when a source has no k data."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import PyQt5

from open_materials import DEFAULT_RGB, OpticalRecord
from optical_sampling_dialog import OpticalSamplingDialog, W


class OpticalSamplingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def dialog(self, extinction=(), initial=DEFAULT_RGB):
        record = OpticalRecord(id='test', group='试样', name='测试', sample='薄膜', citation='来源',
                               path='test', low=405, high=635, points=(405, 635),
                               indices=(1.6, 1.5), extinction=extinction)
        dialog = OpticalSamplingDialog(record, initial)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        return dialog

    def test_edits_refresh_readings_and_allow_monochromatic_sampling(self):
        d = self.dialog((0., 2e-7))
        for ch in 'RGB':
            d.inputs[ch].setValue(520)
            self.assertEqual(d.values[ch, 'n'].text(), '1.55')
            self.assertEqual(float(d.values[ch, 'k'].text()), 1e-7)
            self.assertAlmostEqual(float(d.values[ch, 'mu_a'].text()), .00241661, places=8)
        self.assertEqual(d.wavelengths(), (520, 520, 520))
        self.assertFalse(d.plot.grab().isNull())
        d.apply.click()
        self.assertEqual(d.result(), W.QDialog.Accepted)

    def test_range_limits_zero_extinction_and_default_reset(self):
        initial = [615, 525, 445]
        d = self.dialog((0., 2e-7), initial)
        self.assertEqual(d.wavelengths(), tuple(initial))
        d.inputs['R'].setValue(750)
        d.inputs['B'].setValue(350)
        self.assertEqual(d.wavelengths(), (635, 525, 405))
        self.assertEqual(d.values['B', 'k'].text(), '0')
        self.assertEqual(d.values['B', 'mu_a'].text(), '0')
        d.reset.click()
        self.assertEqual(d.wavelengths(), DEFAULT_RGB)
        d.cancel.click()
        self.assertEqual(d.result(), W.QDialog.Rejected)
        self.assertEqual(initial, [615, 525, 445])

    def test_missing_extinction_and_small_screen(self):
        d = self.dialog()
        d.resize(500, 360)
        self.app.processEvents()
        for ch in 'RGB':
            self.assertEqual(d.values[ch, 'k'].text(), '—')
            self.assertEqual(d.values[ch, 'mu_a'].text(), '—')
        self.assertIn('保留', d.hint.text())
        self.assertEqual(d.size().width(), 500)
        self.assertEqual(d.size().height(), 360)
        self.assertTrue(d.apply.isVisible())
        self.assertTrue(d.reset.isVisible())

    def test_incomplete_wavelength_cannot_apply_previous_value(self):
        d = self.dialog()
        edit = d.inputs['G'].lineEdit()
        edit.setText('52')
        self.assertFalse(d.apply.isEnabled())
        edit.setText('526')
        self.assertTrue(d.apply.isEnabled())
        self.assertEqual(d.wavelengths()[1], 526)
