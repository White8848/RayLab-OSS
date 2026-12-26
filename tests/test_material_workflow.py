"""End-to-end library actions and the boundary between library and project state."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import PyQt5

import assembly
from assembly_studio import MainWindow
import materials_dialog as md
from material_library import load_library, save_library
from project_draft import blank_project
from project_templates import create_project
from raylab_ai import project
from ui_kit import C, Qt, W


class MaterialWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / '个人库.json'
        self.enterContext(patch.object(md, 'LIBRARY', self.path))
        self.prompt = self.enterContext(patch.object(md, 'project_prompt', return_value=W.QDialogButtonBox.Cancel))
        self.choose_file = self.enterContext(patch.object(W.QFileDialog, 'getSaveFileName'))

    def dialog(self, *args):
        d = md.MaterialDialog(*args)
        self.addCleanup(d.deleteLater)
        d.show()
        self.app.processEvents()
        return d

    def window(self):
        win = MainWindow()
        self.enterContext(patch.object(win, 'confirm', return_value=True))
        self.enterContext(patch.object(win, 'store_layout'))
        self.addCleanup(win.close)
        self.errors = self.enterContext(patch.object(win, 'error'))
        return win

    def test_standalone_and_empty_draft_can_manage_materials(self):
        w = self.window()
        self.assertTrue(w.material_button.isEnabled())
        self.assertTrue(w.material_action.isEnabled())
        with patch.object(md.MaterialDialog, 'exec_', return_value=W.QDialog.Rejected) as show:
            w.material_button.click()
            self.assertIsNone(w.project)
            w.assign(SimpleNamespace(task='new', name='草稿', path=None,
                                     cfg=blank_project(), parts=[], result=None))
            w.busy(False)
            before = deepcopy(w.project)
            w.material_action.trigger()
            self.assertEqual(show.call_count, 2)
            self.assertEqual(before, w.project)
            w.busy(True)
            self.assertFalse(w.material_button.isEnabled())
            self.assertFalse(w.material_action.isEnabled())
        self.errors.assert_not_called()

    def test_edit_filter_save_rename_and_delete(self):
        d = self.dialog()
        self.assertTrue(d.apply.isHidden())
        d.search.setText('pmma')
        d.category.setCurrentIndex(d.category.findData('opaque'))
        self.assertTrue(d.no_matches.isVisible())
        d.category.setCurrentIndex(d.category.findData('glass'))
        names = [k for k, item in d.items.items() if not item.isHidden()]
        self.assertIn(('preset', 'PMMA · 透明'), names)
        group = d.items['preset', 'PMMA · 透明'].parent()
        presets = [key for key in names if key[0] == 'preset']
        self.assertIn(f'({len(presets)}/{group.childCount()})', group.text(0))
        self.assertFalse(d.delete.isEnabled())
        d.new.click()
        self.assertFalse(d.save.isEnabled())
        d.name.setText('磨砂 A')
        d.kind.setCurrentIndex(d.kind.findData('glass'))
        d.base['mu_s'].setValue(3.)
        d.channels['R']['loading'].setText('1.5')
        d.channels['G']['loading'].setText('0')
        self.assertEqual(d.glass_values['R', 'mu_s'].text(), '1.5')
        self.assertEqual(d.glass_values['G', 'mu_s'].text(), '0')
        self.assertEqual(d.glass_values['B', 'mu_s'].text(), '3')
        d.save.click()
        self.assertEqual(d.search.text(), '')
        d.name.setText('磨砂 B')
        d.rename.click()
        self.assertEqual(list(load_library(self.path)), ['磨砂 B'])
        d.delete.click()
        self.assertIn('磨砂 B', d.personal)
        self.prompt.return_value = W.QDialogButtonBox.Yes
        d.delete.click()
        self.assertEqual(load_library(self.path), {})

    def test_import_preview_and_export_scopes(self):
        source = self.root / '导入.csv'
        save_library(self.path, {'A': dict(kind='glass', ior=1.6)})
        save_library(source, {'A': dict(kind='opaque', rho=.31), 'B': dict(kind='ignore')})
        d = self.dialog()
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        d.import_file(source)
        self.assertEqual(list(d.personal), ['A'])

        def select_one():
            preview = self.app.activeModalWidget()
            preview.table.item(1, 0).setCheckState(Qt.Unchecked)
            preview.apply.click()

        C.QTimer.singleShot(0, select_one)
        with patch.object(W.QFileDialog, 'getOpenFileName', return_value=(str(source), '')):
            d.load.click()
        self.assertEqual(list(d.personal), ['A', 'A (2)'])
        self.assertEqual(d.name.text(), 'A (2)')
        self.assertEqual(load_library(self.path)['A']['ior'], 1.6)
        for action, name, fmt, expected in [
            (0, 'current', '*.csv', {'A (2)': d.personal['A (2)']}),
            (1, 'personal', '*.json', d.personal),
            (3, 'all', '*.csv', md.PRESETS),
        ]:
            self.choose_file.return_value = (str(self.root / name), fmt)
            d.export.menu().actions()[action].trigger()
            self.assertEqual(load_library(self.root / (name + fmt[1:])), expected)
        self.prompt.assert_not_called()

    def test_export_current_uses_selected_source_part_when_material_is_unnamed(self):
        cfg = create_project(directory=self.root)
        cfg['materials'].append(dict(kind='glass', name='侧面透镜', ior=1.61))
        d = self.dialog(cfg, 0)
        d.tree.setCurrentItem(d.items['project', 1])
        target = self.root / '当前材料.csv'
        self.choose_file.return_value = (str(target), '*.csv')
        d._export('current')
        exported = load_library(target)
        self.assertEqual(list(exported), ['侧面透镜'])
        self.assertEqual(exported['侧面透镜']['ior'], 1.61)
        self.assertNotIn('library_name', cfg['materials'][1])

    def test_public_filter_export_and_custom_sampling_survive_project_and_library(self):
        cfg = create_project(directory=self.root)
        d = self.dialog(cfg, 0)
        d.origin.setCurrentIndex(d.origin.findData('public'))
        d.search.setText('亚克力')
        visible = {key for key, item in d.items.items() if not item.isHidden()}
        key = ('public', 'PMMA · 三菱')
        self.assertIn(key, visible)
        self.assertTrue(all(source == 'public' for source, _ in visible))
        d.search.setText('Mitsubishi')
        d.tree.setCurrentItem(d.items[key])
        self.assertIn('Zhang', d.citation.text())
        self.assertTrue(d.sample_button.isVisible())
        initial = deepcopy(md.PUBLIC[key[1]])
        d.base['mu_s'].setValue(2.)
        d.base['loading'].setValue(1.)
        d.rough.setValue(5.)

        def custom():
            modal = self.app.activeModalWidget()
            modal.inputs['R'].setValue(625)
            modal.apply.click()

        C.QTimer.singleShot(0, custom)
        d.sample_button.click()
        edited = d.values()
        self.assertEqual(edited['optical_ref']['rgb_nm'], [625, 530, 460])
        self.assertAlmostEqual(edited['spectral']['R']['ior'], 1.491145)
        self.assertNotEqual(edited['spectral']['R']['mu_a'], initial['spectral']['R']['mu_a'])
        self.assertEqual((edited['mu_s'], edited['loading'], edited['roughness']), (2., 1., 5.))
        self.assertEqual(md.PUBLIC[key[1]], initial)
        for scope, suffix, expected in [('public', 'json', md.PUBLIC),
                                         ('plastics', 'csv', md.PUBLIC_GROUPS['光学塑料'])]:
            path = self.root / f'{scope}.{suffix}'
            self.choose_file.return_value = (str(path), '*.' + suffix)
            d._export(scope)
            self.assertEqual(load_library(path), expected)
        d.name.setText('台架 A')
        d.save.click()
        self.assertEqual(load_library(self.path)['台架 A'], md._optics(edited))
        self.assertTrue(d._can_leave())
        d.apply.click()
        self.assertEqual(d.result(), W.QDialog.Accepted)
        cfg['materials'][0] = d.values()
        project.check(cfg)
        path = self.root / '公开塑料.json'
        project.write(path, cfg)
        reopened = self.dialog(project.open_flat(path), 0)
        self.assertEqual(reopened.values(), cfg['materials'][0])
        self.assertIn('625', reopened.reference_note.text())
        reopened.tree.setCurrentItem(reopened.items['preset', 'PMMA · 透明'])
        self.assertNotIn('optical_ref', reopened.values())
        self.assertFalse(reopened.reference_panel.isVisible())
        self.prompt.assert_not_called()

    def test_n_only_resample_preserves_user_absorption_and_handles_unknown_source(self):
        d = self.dialog()
        d.tree.setCurrentItem(d.items['public', 'PVP · König'])
        self.assertIn('强吸收', d.guide.text())
        d.tree.setCurrentItem(d.items['public', 'ZEONEX E48R'])
        self.assertNotIn('强吸收', d.guide.text())
        self.assertIn('未提供吸收', d.reference_note.text())
        d.channels['B']['mu_a'].setText('0.03')
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().cancel.click())
        before = d.values()
        d.sample_button.click()
        self.assertEqual(d.values(), before)

        def sample_blue():
            modal = self.app.activeModalWidget()
            modal.inputs['B'].setValue(450)
            modal.apply.click()

        C.QTimer.singleShot(0, sample_blue)
        d.sample_button.click()
        edited = d.values()
        self.assertEqual(edited['spectral']['B']['mu_a'], .03)
        self.assertNotEqual(edited['spectral']['B']['ior'], before['spectral']['B']['ior'])
        edited['optical_ref']['id'] = 'future-record'
        save_library(self.path, {'新数据': edited})
        unknown = self.dialog()
        self.assertFalse(unknown.sample_button.isVisible())
        self.assertIn('未收录', unknown.citation.text())
        self.assertEqual(unknown.values(), edited)
        self.prompt.assert_not_called()

    def test_apply_undo_save_and_reload_keep_geometry_and_library_independent(self):
        w = self.window()
        cfg = create_project(directory=self.root)
        cfg['materials'][0].update(parent=-1, interface='fresnel',
                                   surfaces=[dict(mode='interface', selector={'type': 'all'}, roughness=2.)])
        parts = assembly.get_parts(cfg)
        w.assign(SimpleNamespace(task='import', path=cfg['cache'], cfg=cfg, parts=parts, result=None))
        w.busy(False)
        w.refresh()
        source = '分色反射层'

        def apply_material():
            d = self.app.activeModalWidget()
            d.tree.setCurrentItem(d.items['preset', source])
            d.apply.click()

        C.QTimer.singleShot(0, apply_material)
        w.material_action.trigger()
        self.errors.assert_not_called()
        material = w.project['materials'][0]
        self.assertEqual(material['library_name'], source)
        for key in ('name', 'interface', 'parent', 'surfaces'):
            self.assertEqual(material[key], cfg['materials'][0][key])
        self.assertEqual(material['spectral'], md.PRESETS[source]['spectral'])
        self.assertIn(source, w.material_source.text())
        w.history(-1)
        self.assertEqual(w.project, cfg)
        w.history(1)
        self.assertEqual(w.project['materials'][0], material)
        path = self.root / '工程.json'
        self.choose_file.return_value = (str(path), '')
        self.assertTrue(w.save_project())
        self.assertEqual(project.read(path)['cache'], Path(cfg['cache']).name)
        save_library(self.path, {source: dict(kind='glass', ior=1.53)})
        reopened = project.open_flat(path)
        project.check(reopened)
        self.assertEqual(reopened['materials'][0], material)
        d = self.dialog(reopened, 0, w)
        self.assertEqual(d.values(), material)
        self.choose_file.return_value = (str(path), '')
        d._export('project')
        self.assertEqual(project.open_flat(path), reopened)
        self.prompt.assert_called_once()
        self.choose_file.return_value = (str(self.root / '导出.json'), '')
        d._export('project')
        entry, = load_library(self.root / '导出.json').values()
        self.assertEqual(entry, md.PRESETS[source])

    def test_cancellation_bad_input_and_concurrent_updates_are_safe(self):
        save_library(self.path, {'A': dict(kind='opaque')})
        d = self.dialog()
        d.base['rho'].setValue(.42)
        d.tree.setCurrentItem(d.items['preset', '理想镜面'])
        self.assertEqual(d.name.text(), 'A')
        self.assertEqual(d.base['rho'].value(), .42)
        d.save.click()
        self.assertNotEqual(load_library(self.path)['A']['rho'], .42)
        d.channels['R']['rho'].setText('nan')
        self.assertRaises(ValueError, d.values)
        save_library(self.path, {'B': dict(kind='glass')})
        d.channels['R']['rho'].clear()
        d.name.setText('C')
        d.save.click()
        self.assertEqual(list(load_library(self.path)), ['B'])
        self.assertIn('其他窗口', self.prompt.call_args.args[2])
        self.path.write_text('invalid', encoding='utf8')
        damaged = self.dialog()
        self.assertFalse(damaged.save.isEnabled())
        self.assertFalse(damaged.load.isEnabled())
        self.choose_file.return_value = (str(self.path), '')
        damaged._export('preset')
        self.assertEqual(self.path.read_text('utf8'), 'invalid')
