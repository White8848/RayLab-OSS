"""Exercise the Qt document lifecycle, including actual worker completion."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import PyQt5

import assembly_studio as studio
from assembly_studio import C, W, MainWindow
from project_dialog import NewProjectDialog
from project_draft import is_draft
from project_templates import create_project
from raylab_ai import project


class ProjectWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch('project_templates.WORK_DIR', self.folder / 'work'))
        self.enterContext(patch.object(studio, 'WORK_DIR', self.folder / 'work'))
        self.window = w = MainWindow()
        self.addCleanup(self.cleanup_window)
        self.errors = self.enterContext(patch.object(w, 'error'))
        self.open_file = self.enterContext(patch.object(W.QFileDialog, 'getOpenFileName', return_value=('', '')))
        self.save_file = self.enterContext(patch.object(W.QFileDialog, 'getSaveFileName', return_value=('', '')))

    def cleanup_window(self):
        w = self.window
        if w.worker:
            w.stop_simulation()
            w.worker.wait()
            self.app.processEvents()
        with patch.object(w, 'confirm', return_value=True), patch.object(w, 'store_layout'):
            w.close()
        w.deleteLater()
        self.app.processEvents()

    def finish(self, *, failed=False):
        w = self.window
        deadline = time.monotonic() + 40
        while w.worker is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIsNone(w.worker)
        self.assertEqual(w.failed, failed, w.error_text)
        self.assertTrue(w.new_button.isEnabled())
        if not failed:
            self.errors.assert_not_called()

    def new(self, template='blank'):
        def choose():
            d = self.app.activeModalWidget()
            d.name.setText('  光学设计 01.json  ')
            for button in d.options.buttons():
                if button.property('template') == template:
                    button.click()
            d.create.click()

        w = self.window
        C.QTimer.singleShot(0, choose)
        (w.new_action.trigger if w.project else w.start_page.new_button.click)()
        self.assertFalse(w.new_action.isEnabled())
        self.assertFalse(w.save_button.isEnabled())
        self.finish()
        self.assertEqual(w.current_name, '光学设计 01')
        self.assertTrue(w.has_unsaved_changes())
        self.assertIsNone(w.project_path)
        self.assertTrue(w.save_button.isEnabled())
        self.assertTrue(w.doc.text().startswith('*'))

    def reopen(self, path):
        self.open_file.return_value = (str(path), '')
        self.window.open_button.click()
        self.finish()

    def test_start_and_dialog_validation(self):
        w = self.window
        self.assertFalse(w.run_button.isEnabled())
        self.assertFalse(w.save_as_action.isEnabled())
        self.assertEqual(w.new_action.shortcut(), studio.G.QKeySequence('Ctrl+N'))
        self.assertEqual(w.save_as_action.shortcut(), studio.G.QKeySequence('Ctrl+Shift+S'))
        d = NewProjectDialog(w)
        self.assertEqual(d.template(), 'blank')
        for name in ('', '  ', '.json', '.raylab', '...', 'CON', '../part', 'bad:name'):
            d.name.setText(name)
            self.assertFalse(d.create.isEnabled(), name)
        d.name.setText('方案 1.RayLab')
        self.assertEqual(d.project_name(), '方案 1')
        self.assertTrue(d.create.isEnabled())
        d.show()
        self.app.processEvents()
        for button in d.options.buttons():
            self.assertGreaterEqual(button.height(), button.layout().sizeHint().height())
        d.reject()

    def test_blank_save_reopen_attach_and_save_in_place(self):
        self.check_draft('.raylab', '')

    def test_stop_fixed_during_trace_preserves_previous_result_and_can_rerun(self):
        self.enterContext(patch('compute_device.local_settings',
                                return_value=dict(backend='cpu', threads=2, device=-1)))
        w = self.window
        self.new('mirror')
        w.fields['rays'].setValue(3000)
        w.start()
        self.finish()
        previous = w.result
        w.fields['rays'].setValue(99_999_999)
        w.run_button.click()
        self.assertTrue(w.run_button.isEnabled())
        self.assertTrue(w.stop_action.isEnabled())
        self.assertIn('停止仿真', w.run_button.text())
        deadline = time.monotonic() + 10
        while w.worker and '已追迹' not in w.status.text() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIn('299,999,997', w.status.text())
        w.run_button.click()
        self.assertFalse(w.run_button.isEnabled())
        self.assertFalse(w.stop_action.isEnabled())
        self.finish()
        self.assertIs(w.result, previous)
        self.assertIn('已停止', w.device.text())
        self.assertTrue(w.run_button.isEnabled())
        self.assertTrue(w.save_button.isEnabled())
        self.assertFalse(w.export.isEnabled())  # settings no longer match the previous result
        self.assertTrue(w.progress.isHidden())
        w.fields['rays'].setValue(4000)
        w.start()
        self.finish()
        self.assertEqual(w.result['total_rays'], 12000)
        self.assertTrue(w.export.isEnabled())

    def test_stop_after_trace_before_queued_finish_does_not_publish(self):
        self.new('mirror')
        w = self.window
        w.fields['rays'].setValue(3000)
        with patch('compute_device.local_settings', return_value=dict(backend='cpu', threads=1, device=-1)):
            w.start()
            self.assertTrue(w.worker.wait(10000))
            self.assertIsNotNone(w.worker.result)
            w.stop_action.trigger()
            self.finish()
        self.assertIsNone(w.result)
        self.assertFalse(w.export.isEnabled())

    def test_close_during_run_stops_before_prompt_and_respects_cancel_or_save(self):
        self.new('plate')
        w = self.window
        w.show()
        w.fields['rays'].setValue(99_999_999)
        destination = self.folder / 'after-stop.raylab'
        self.save_file.return_value = (str(destination), '')
        for answer in (W.QDialogButtonBox.Cancel, W.QDialogButtonBox.Save):
            with patch.object(studio, 'project_prompt', return_value=answer) as prompt:
                w.start()
                self.assertFalse(w.close())
                self.assertTrue(w.worker.stop_requested.is_set())
                self.assertFalse(w.close())
                prompt.assert_not_called()
                self.finish()
                prompt.assert_called_once()
                self.assertFalse(w._close_after_stop)
                self.assertEqual(w.isVisible(), answer == W.QDialogButtonBox.Cancel)
        with ZipFile(destination) as bundle:
            self.assertEqual(json.loads(bundle.read('project.json'))['rays'], 99_999_999)

    def test_blank_json_save_reopen_attach_and_save_in_place(self):
        self.check_draft('.json', '光学工程 JSON (*.json)')

    def check_draft(self, suffix, selected_filter):
        w = self.window
        self.new()
        self.assertTrue(is_draft(w.project))
        self.assertFalse(w.pick_receiver.isEnabled())
        self.assertFalse(w.run_button.isEnabled())
        self.assertFalse(w.tabs.button(0).isEnabled())
        self.assertTrue(w.tabs.button(1).isEnabled())
        self.assertEqual(w.page_stack.currentIndex(), 1)
        w.fields['mcd0'].setValue(654)
        w.history(-1)
        self.assertEqual(w.project['mcd'][0], 100)
        w.history(1)
        w.fields['rays'].setValue(2300)
        path = self.folder / ('光学设计 01' + suffix)
        self.save_file.return_value = (str(path.with_suffix('')), selected_filter)
        w.save_button.click()
        self.assertEqual(Path(self.save_file.call_args.args[2]).name, '光学设计 01.raylab')
        self.assertEqual(w.project_path, path)
        self.assertFalse(w.has_unsaved_changes())
        if suffix == '.raylab':
            with ZipFile(path) as archive:
                self.assertNotIn('model.npz', archive.namelist())
                self.assertTrue(is_draft(json.loads(archive.read('project.json'))))
        else:
            self.assertTrue(is_draft(project.read(path)))
        self.reopen(path)
        self.assertEqual(w.project['mcd'][0], 654)
        mesh = create_project('plate')['cache']
        self.open_file.return_value = (mesh, '')
        with patch.object(w, 'confirm', return_value=False) as confirm:
            w.start_page.import_button.click()
            self.finish()
            confirm.assert_not_called()
        self.assertEqual(w.project_path, path)
        self.assertTrue(w.has_unsaved_changes())
        self.assertNotIn('draft', w.project)
        self.assertTrue(w.pick_receiver.isEnabled())
        self.assertTrue(w.run_button.isEnabled())
        self.assertEqual(w.project['rays'], 2300)
        self.assertEqual(w.project['mcd'][0], 654)
        self.assertFalse(w.undo_stack)
        w.save_action.trigger()
        self.save_file.assert_called_once()
        if suffix == '.raylab':
            with ZipFile(path) as archive:
                self.assertEqual(archive.read('model.npz'), Path(mesh).read_bytes())
        else:
            self.assertEqual(project.open_flat(path), w.project)
        self.reopen(path)
        self.assertTrue(w.run_button.isEnabled())
        self.assertEqual(w.project['rays'], 2300)
        self.assertFalse(w.has_unsaved_changes())

    def test_convert_json_move_package_and_save_back_to_json(self):
        w = self.window
        source = self.folder / '原工程'
        cfg = create_project('plate', directory=source)
        curve = source / '配光.csv'
        curve.write_bytes(b'0,1\n90,0\n')
        base = source / '旧工程.json'
        project.write(base, dict(cfg, backend='cpu', source_mode='angular', angle_csv=curve.name))
        original = base.read_bytes()
        self.reopen(base)
        package = self.folder / '可移植.raylab'
        self.save_file.return_value = (str(package), '')
        self.assertTrue(w.save_as())
        self.assertEqual(base.read_bytes(), original)
        self.assertEqual(w.project_path, package)
        self.assertFalse(w.has_unsaved_changes())

        # Move only the archive, leaving all original paths unavailable.
        destination = self.folder / '新位置'
        destination.mkdir()
        moved = package.rename(destination / package.name)
        source.rename(self.folder / '备份')
        self.reopen(moved)
        self.assertEqual(w.project_path, moved)
        self.assertNotIn('backend', w.project)
        self.assertEqual(Path(w.project['angle_csv']).read_bytes(), b'0,1\n90,0\n')
        self.assertTrue(w.run_button.isEnabled())
        w.fields['rays'].setValue(4200)
        self.assertTrue(w.save_project())
        self.save_file.assert_called_once()
        with ZipFile(moved) as archive:
            doc = json.loads(archive.read('project.json'))
            self.assertEqual(doc['rays'], 4200)
            self.assertEqual(doc['backend'], 'cpu')
        w.file_stamp -= 1
        with patch.object(studio, 'project_prompt', return_value=W.QDialogButtonBox.Cancel) as prompt:
            self.assertFalse(w.save_project())
            prompt.assert_called_once()

        copy = destination / '另存.json'
        self.save_file.return_value = (str(copy), '')
        self.assertTrue(w.save_as())
        self.assertEqual(w.project_path, copy)
        self.assertFalse(w.has_unsaved_changes())
        self.reopen(copy)
        self.assertEqual(w.project['rays'], 4200)
        exported = project.open_flat(copy)
        self.assertEqual(exported['backend'], 'cpu')
        for node, key in project.refs(exported):
            self.assertTrue(Path(node[key]).is_relative_to(destination))
        self.assertEqual(Path(exported['angle_csv']).read_bytes(), b'0,1\n90,0\n')

    def test_template_mesh_and_save_as_preserve_history_and_valid_results(self):
        w = self.window
        self.new('mirror')
        self.assertTrue(w.run_button.isEnabled())
        w.fields['rays'].setValue(3000)
        with patch('compute_device.local_settings', return_value=dict(backend='cpu', threads=1, device=-1)):
            w.run_button.click()
            self.finish()
        self.assertTrue(w.export.isEnabled())
        path = self.folder / '反射镜.json'
        self.save_file.return_value = (str(path), '')
        self.assertTrue(w.save_project())
        self.assertEqual(Path(w.project['cache']).parent, self.folder)
        self.assertEqual(project.open_flat(path), w.project)
        self.assertEqual(w.cfg, w.project)
        self.assertTrue(w.export.isEnabled())
        self.assertFalse(w.has_unsaved_changes())
        w.history(-1)
        self.assertTrue(w.has_unsaved_changes())
        self.assertFalse(w.export.isEnabled())
        w.history(1)
        self.assertFalse(w.has_unsaved_changes())
        self.assertTrue(w.export.isEnabled())
        copy = self.folder / '其他目录' / '方案二.json'
        copy.parent.mkdir()
        self.save_file.return_value = (str(copy), '')
        w.save_as_action.trigger()
        self.assertEqual(w.project_path, copy)
        self.assertEqual(project.open_flat(copy), w.project)
        self.assertEqual(Path(w.project['cache']).parent, copy.parent)
        self.assertTrue(w.export.isEnabled())
        self.new()
        self.assertIsNone(w.view.triangles)
        self.assertIsNone(w.result)
        self.assertFalse(w.export.isEnabled())
        self.assertFalse(w.undo_stack)
        self.assertEqual(w.receivers.rowCount(), 0)
        self.assertTrue(w.start_page.import_button.isEnabled())

    def test_bundle_keeps_solution_history_and_replayable_study(self):
        from study_dialog import StudyDialog

        w = self.window
        self.new('mirror')
        w.fields['rays'].setValue(3000)
        with patch('compute_device.local_settings', return_value=dict(backend='cpu', threads=1, device=-1)):
            w.start()
            self.finish()
        path = self.folder / '反射镜.raylab'
        self.save_file.return_value = (str(path), '')
        self.assertTrue(w.save_project())
        self.assertEqual(list(self.folder.glob('*.npz')), [])
        private = Path(w.project['cache'])
        self.assertTrue(private.is_file())
        w.history(-1)
        self.assertFalse(w.export.isEnabled())
        w.history(1)
        self.assertTrue(w.export.isEnabled())
        self.assertFalse(w.has_unsaved_changes())
        report = self.folder / '报告.json'
        self.save_file.return_value = (str(report), '')
        w.export_result('json')
        self.assertEqual(project.read(report)['scene']['cache'], '反射镜.raylab!/model.npz')
        study = self.folder / '扫描.json'
        self.save_file.return_value = (str(study), '')
        dialog = StudyDialog(w.project, parent=w)
        dialog.scan.study = dict(project=deepcopy(w.project), mode='scan', rows=[])
        dialog.scan.export('json')
        self.assertEqual(dialog.scan.study['project'], w.project)
        dialog.reject()
        self.new()
        self.assertFalse(private.exists())
        replay = project.read(study)['project']
        self.assertEqual(Path(replay['cache']).parent, self.folder)
        project.check(replay)

    def test_changed_input_cannot_replace_a_saved_bundle(self):
        w = self.window
        self.new('plate')
        path = self.folder / '保留.raylab'
        self.save_file.return_value = (str(path), '')
        self.assertTrue(w.save_project())
        before = path.read_bytes()
        self.save_file.return_value = (str(Path(w.project['cache']).with_name('临时.raylab')), '')
        self.assertFalse(w.save_as())
        self.errors.assert_called_once()
        self.errors.reset_mock()
        self.new('mirror')
        mesh = Path(w.project['cache'])
        mesh.write_bytes(Path(create_project('plate')['cache']).read_bytes())
        self.save_file.return_value = (str(path), '')
        self.assertFalse(w.save_project())
        self.errors.assert_called_once()
        self.assertIsNone(w.project_path)
        self.assertTrue(w.has_unsaved_changes())
        self.assertEqual(path.read_bytes(), before)

    def test_cancel_or_failed_save_does_not_replace_unsaved_project(self):
        w = self.window
        self.open_file.return_value = (create_project()['cache'], '')
        w.import_cad()
        self.finish()
        original = deepcopy(w.project)
        self.assertTrue(w.has_unsaved_changes())
        with patch.object(studio, 'project_prompt', return_value=W.QDialogButtonBox.Save) as prompt:
            self.open_file.return_value = ('', '')
            w.open_project()
            C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
            w.new_button.click()
            prompt.assert_not_called()
            self.open_file.return_value = ('other.json', '')
            w.open_project()
            self.save_file.assert_called_once()
            self.save_file.return_value = (str(self.folder / 'missing' / 'p.json'), '')
            w.open_project()
        self.errors.assert_called_once()
        self.assertIsNone(w.worker)
        self.assertIsNone(w.project_path)
        self.assertEqual(w.project, original)
        self.assertTrue(w.has_unsaved_changes())
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertFalse(w.close())
        self.assertEqual(w.project, original)

    def test_bad_file_keeps_current_solution_and_export_enabled(self):
        w = self.window
        self.new('plate')
        w.fields['rays'].setValue(1000)
        with patch('compute_device.local_settings', return_value=dict(backend='cpu', threads=1, device=-1)):
            w.start()
            self.finish()
        previous = w.result
        path = self.folder / 'invalid.npz'
        with np.load(w.project['cache']) as mesh:
            np.savez(path, **dict(mesh, bbox=np.zeros((1, 2, 2))))
        with patch.object(studio, 'project_prompt', return_value=W.QDialogButtonBox.Discard):
            self.open_file.return_value = (str(path), '')
            w.import_cad()
            self.finish(failed=True)
            corrupted = self.folder / '损坏.raylab'
            corrupted.write_bytes(b'not a zip')
            self.open_file.return_value = (str(corrupted), '')
            w.open_project()
            self.finish(failed=True)
        self.assertIs(w.result, previous)
        self.assertTrue(w.export.isEnabled())
        self.assertTrue(w.has_unsaved_changes())
        self.assertTrue(w.undo_stack)

    def test_external_change_and_recipe_are_protected(self):
        w = self.window
        base, recipe = self.folder / 'base.json', self.folder / 'recipe.json'
        project.write(base, dict(create_project(), backend='cpu', cpu_threads=1))
        self.reopen(base)
        self.assertNotIn('backend', w.project)
        w.fields['rays'].setValue(1000)
        self.assertTrue(w.save_project())
        self.assertEqual(project.read(base)['backend'], 'cpu')
        other = base.read_bytes() + b'\n'
        base.write_bytes(other)
        w.file_stamp -= 1
        with patch.object(studio, 'project_prompt', return_value=W.QDialogButtonBox.Cancel):
            self.assertFalse(w.save_project())
        self.assertEqual(base.read_bytes(), other)
        project.write(recipe, dict(schema_version='2.0', extends=base.name))
        with patch.object(studio, 'WORK_DIR', self.folder / 'work'):
            self.reopen(recipe)
        self.assertIsNone(w.project_path)
        self.save_file.return_value = (str(recipe), '')
        self.assertFalse(w.save_project())
        self.assertNotEqual(Path(self.save_file.call_args.args[2]), recipe)
        self.assertEqual(json.loads(recipe.read_bytes())['extends'], base.name)
        self.errors.assert_called_once()
