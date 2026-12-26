"""Preview selections are independent of library I/O and merge behavior."""
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import PyQt5

from material_import_dialog import MaterialImportDialog, Qt, W


class MaterialImportDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.incoming = {
            '平板': dict(kind='glass', ior=1.5, mu_a=.01, mu_s=2.4, roughness=3),
            '镜面': dict(kind='opaque', rho=.94, specular=.8, spectral={'G': {'rho': .9}}),
            '支架': dict(kind='ignore'),
        }
        self.library = {'镜面': dict(kind='opaque', rho=.4, specular=.2)}

    def dialog(self):
        d = MaterialImportDialog(self.incoming, self.library, Path('导入') / '材料.csv')
        self.addCleanup(d.close)
        d.show()
        self.app.processEvents()
        return d

    def test_preview_counts_and_untouched_input(self):
        before = deepcopy((self.incoming, self.library))
        d = self.dialog()
        self.assertEqual(d.conflict_policy(), 'copy')
        self.assertEqual(d.selected_entries(), self.incoming)
        self.assertEqual(d.apply.text(), '导入 3 项')
        self.assertTrue(d.apply.isEnabled())
        self.assertEqual(d.table.item(0, 3).text(), '新增')
        self.assertEqual(d.table.item(1, 3).text(), '同名')
        self.assertIn('1.5', d.table.item(0, 2).text())
        self.assertIn('0.94', d.table.item(1, 2).text())
        self.assertIn('0.4', d.table.item(1, 3).toolTip())
        d.policy.setCurrentIndex(d.policy.findData('replace'))
        self.assertEqual(d.conflict_policy(), 'replace')
        self.assertEqual(d.apply.text(), '导入 3 项')
        self.assertIn('覆盖 1 项', d.status.text())
        d.cancel.click()
        self.assertEqual(d.result(), W.QDialog.Rejected)
        self.assertEqual((self.incoming, self.library), before)

    def test_skip_does_not_remove_checked_names_from_selection(self):
        d = self.dialog()
        d.policy.setCurrentIndex(d.policy.findData('skip'))
        self.assertEqual(d.apply.text(), '导入 2 项')
        self.assertEqual(d.selected_entries(), self.incoming)
        d.none_button.click()
        self.assertFalse(d.apply.isEnabled())
        self.assertFalse(d.policy.isEnabled())
        d.table.item(1, 0).setCheckState(Qt.Checked)
        self.assertEqual(d.selected_entries(), {'镜面': self.incoming['镜面']})
        self.assertFalse(d.apply.isEnabled())
        self.assertTrue(d.policy.isEnabled())
        d.accept()
        self.assertTrue(d.isVisible())
        d.all_button.click()
        self.assertEqual(d.apply.text(), '导入 2 项')
        d.table.item(1, 0).setCheckState(Qt.Unchecked)
        self.assertEqual(list(d.selected_entries()), ['平板', '支架'])
        self.assertFalse(d.policy.isEnabled())
        d.apply.click()
        self.assertEqual(d.result(), W.QDialog.Accepted)

    def test_new_names_only_fit_small_screen(self):
        self.library.clear()
        d = self.dialog()
        d.resize(550, 315)
        self.app.processEvents()
        self.assertFalse(d.policy.isVisible())
        self.assertEqual(d.width(), 550)
        self.assertGreaterEqual(d.table.viewport().height(), d.table.rowHeight(0))
        self.assertTrue(d.apply.isEnabled())

    def test_empty_library_disables_import(self):
        self.incoming.clear()
        d = self.dialog()
        self.assertEqual(d.selected_entries(), {})
        self.assertFalse(d.apply.isEnabled())
        self.assertFalse(d.all_button.isEnabled())
        self.assertFalse(d.none_button.isEnabled())
