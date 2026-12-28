"""Offline checks for update scheduling, settings and the desktop entry points."""
import os
from pathlib import Path
import tempfile
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

import PyQt5
from PyQt5 import QtWidgets as W
from PyQt5.QtTest import QTest

from app_paths import APP_VERSION
import github_updates as github
from update_dialog import UpdateDialog


class UpdateDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ini = self.root / 'updates.ini'
        self.parent = W.QWidget()
        self.addCleanup(self.parent.close)
        self.d = UpdateDialog(self.parent, settings_path=self.ini)
        self.addCleanup(self.d._automatic.stop)
        self.button = self.d.version_button(self.parent, dark=True)
        self.release = github.Release('1.2.0', github.RELEASES_URL + '/tag/v1.2.0',
                                      'install.dmg', 'mock', 'a' * 64, 100)
        self.check = self.enterContext(patch.object(github, 'check_update', return_value=self.release))
        self.download = self.enterContext(patch.object(github, 'download_update'))
        self.enterContext(patch('update_dialog.C.QStandardPaths.writableLocation', return_value=str(self.root)))

    def wait_for(self, condition):
        deadline = monotonic() + 4
        while not condition() and monotonic() < deadline:
            QTest.qWait(20)
        self.assertTrue(condition(), self.d.status.text())

    def test_version_matches_both_installers_and_help_opens_update_window(self):
        from assembly_studio import MainWindow
        folder = Path(__file__).resolve().parents[1] / 'packaging'
        self.assertIn(f"VERSION = '{APP_VERSION}'", (folder / 'macos.py').read_text(encoding='utf-8'))
        self.assertIn(f'!define VERSION "{APP_VERSION}"', (folder / 'setup.nsi').read_text(encoding='utf-8'))
        w = MainWindow()
        self.enterContext(patch.object(w, 'store_layout'))
        self.addCleanup(w.close)
        self.addCleanup(w.updates._automatic.stop)
        self.assertIn(APP_VERSION, w.version_button.text())
        w.version_button.click()
        self.assertTrue(w.updates.isVisible())
        self.assertIn(APP_VERSION, w.updates.version.text())
        self.check.assert_not_called()
        w.updates.close()
        self.check.return_value = None
        next(a for a in w.findChildren(W.QAction) if a.text() == '检查更新…').trigger()
        self.wait_for(lambda: w.updates.task is None)
        self.assertTrue(w.updates.isVisible())
        self.assertIn('最新版本', w.updates.status.text())
        self.check.assert_called_once_with(APP_VERSION)
        w.updates.close()

    def test_background_check_does_not_interrupt_or_download_by_default(self):
        d = self.d
        d.start_automatic()
        self.assertTrue(d._automatic.isActive())
        d._automatic.start(1)
        self.wait_for(lambda: d.release is not None)
        self.assertFalse(d.isVisible())
        self.assertIn('有新版', self.button.text())
        self.download.assert_not_called()
        self.button.click()
        self.assertIn(self.release.version, d.status.text())
        self.assertTrue(d.download.isVisible())
        self.check.assert_called_once_with(APP_VERSION)

    def test_opt_out_persists_and_manual_check_still_works(self):
        self.d.auto_check.click()
        reopened = UpdateDialog(self.parent, settings_path=self.ini)
        self.addCleanup(reopened._automatic.stop)
        reopened.start_automatic()
        self.assertFalse(reopened._automatic.isActive())
        self.assertFalse(reopened.auto_download.isEnabled())
        self.check.assert_not_called()
        self.check.side_effect = github.UpdateError('网络不可用')
        reopened.check_now()
        self.wait_for(lambda: reopened.task is None)
        self.assertIn('网络不可用', reopened.status.text())
        self.assertTrue(reopened.check.isEnabled())
        self.assertFalse(reopened._automatic.isActive())
        self.assertFalse(reopened.download.isVisible())
        reopened.close()

    def test_opted_in_download_only_reveals_directory_on_request(self):
        target = self.root / self.release.filename
        target.write_bytes(b'example')
        self.download.return_value = target
        self.d.auto_download.click()
        with patch('update_dialog.G.QDesktopServices.openUrl', return_value=True) as opened:
            self.d._auto_check()
            self.wait_for(lambda: self.d.downloaded == target)
            self.assertEqual(self.download.call_args.args[:2], (self.release, self.root))
            self.assertFalse(self.d.isVisible())
            self.assertIn('已下载', self.button.text())
            opened.assert_not_called()
            self.d.download.click()
            self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), self.root)

    def test_cancel_while_checking_and_downloading_cannot_start_a_second_task(self):
        d = self.d
        started = Event()

        def pending(release, directory, progress, cancelled):
            progress(30, 100)
            started.set()
            deadline = monotonic() + 3
            while not cancelled() and monotonic() < deadline:
                Event().wait(.01)
            raise github.UpdateCancelled()

        self.download.side_effect = pending
        d.check_now()
        d.check_now()
        self.wait_for(lambda: d.task is None)
        d.download.click()
        d.check_now()
        self.wait_for(lambda: started.is_set() and d.progress.value() == 30)
        d.download.click()
        self.wait_for(lambda: d.task is None)
        self.assertIn('已取消', d.status.text())
        self.assertIsNone(d.downloaded)
        self.assertTrue(d.download.isEnabled())
        self.check.assert_called_once()
        self.download.assert_called_once()
