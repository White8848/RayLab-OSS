"""Drag-and-drop routing for the assembly workbench, without loading CAD files."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import PyQt5
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from assembly_studio import MainWindow


class DropImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.window = MainWindow()
        self.window.layout_file = self.folder / 'layout.json'
        self.addCleanup(self.window.close)
        self.confirm = self.enterContext(patch.object(self.window, 'confirm', return_value=True))
        self.launch = self.enterContext(patch.object(self.window, 'launch'))

    def file(self, name):
        path = self.folder / name
        path.touch()
        return C.QUrl.fromLocalFile(str(path))

    def drag(self, *urls):
        # Qt borrows the MIME data for the lifetime of both events.
        self.mime = C.QMimeData()
        self.mime.setUrls(list(urls))
        args = (C.Qt.MoveAction | C.Qt.CopyAction, self.mime, C.Qt.LeftButton, C.Qt.NoModifier)
        enter = G.QDragEnterEvent(C.QPoint(400, 300), *args)
        drop = G.QDropEvent(C.QPointF(400, 300), *args)
        self.window.dragEnterEvent(enter)
        return enter, drop

    def drop(self, event):
        self.window.dropEvent(event)
        self.app.processEvents()

    def test_single_local_file_routes_to_existing_workflow_as_copy(self):
        self.assertTrue(self.window.acceptDrops())
        for extension, task in [('STEP', 'import'), ('stp', 'import'), ('NpZ', 'import'),
                                ('json', 'open'), ('RayLab', 'open')]:
            with self.subTest(extension=extension):
                url = self.file('装配 模型.' + extension)
                enter, drop = self.drag(url)
                self.assertTrue(enter.isAccepted())
                self.assertEqual(enter.dropAction(), C.Qt.CopyAction)
                self.confirm.assert_not_called()
                self.launch.assert_not_called()
                self.drop(drop)
                self.assertTrue(drop.isAccepted())
                self.assertEqual(drop.dropAction(), C.Qt.CopyAction)
                self.confirm.assert_called_once()
                self.launch.assert_called_once()
                self.assertEqual(self.launch.call_args.args[0], task)
                self.assertEqual(Path(self.launch.call_args.kwargs['path']), Path(url.toLocalFile()))
                self.confirm.reset_mock()
                self.launch.reset_mock()

    def test_invalid_or_multiple_items_do_not_prompt_or_launch(self):
        folder = self.folder / 'directory.step'
        folder.mkdir()
        for urls in [(self.file('a.step'), self.file('b.step')), (self.file('mesh.txt'),),
                     (C.QUrl.fromLocalFile(str(folder)),), (C.QUrl('https://example.invalid/a.stp'),)]:
            with self.subTest(urls=urls):
                enter, drop = self.drag(*urls)
                self.assertFalse(enter.isAccepted())
                self.drop(drop)
                self.assertFalse(drop.isAccepted())
        self.confirm.assert_not_called()
        self.launch.assert_not_called()

    def test_cancel_unsaved_changes_preserves_current_project(self):
        self.confirm.return_value = False
        enter, drop = self.drag(self.file('part.stp'))
        self.assertTrue(enter.isAccepted())
        self.drop(drop)
        self.confirm.assert_called_once()
        self.launch.assert_not_called()

    def test_job_starting_during_drag_blocks_drop(self):
        url = self.file('part.step')
        enter, drop = self.drag(url)
        self.assertTrue(enter.isAccepted())
        with patch.object(self.window, 'worker', object()):
            self.drop(drop)
            self.assertFalse(drop.isAccepted())
            self.assertFalse(self.drag(url)[0].isAccepted())
        self.confirm.assert_not_called()
        self.launch.assert_not_called()
