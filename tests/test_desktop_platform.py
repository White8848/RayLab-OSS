"""Exercise both desktop policies without relying on a GPU or display."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import compute_device as devices
import desktop_ui as ui


class DesktopPlatformTests(unittest.TestCase):
    def test_mac_cpu_policy_and_strict_gpu_requests(self):
        with patch.object(devices, 'MACOS', True), patch.object(devices, 'inventory') as probe:
            self.assertEqual(devices.plan({'backend': 'cpu'}), ([('cpu', None)], []))
            for backend in ('cuda', 'optix'):
                queue, notes = devices.plan({'backend': backend, 'strict': True})
                self.assertEqual(queue, [])
                self.assertIn('macOS', notes[0])
                queue, _ = devices.plan({'backend': backend, 'strict': False})
                self.assertEqual(queue, [('cpu', None)])
            probe.assert_not_called()

    def test_mac_metal_selection_and_fallback(self):
        metal = Mock()
        metal.probe.return_value = ('Apple M4 Pro', '')
        devices.inventory.cache_clear()
        self.addCleanup(devices.inventory.cache_clear)
        with patch.object(devices, 'MACOS', True), patch.dict(sys.modules, metal_backend=metal):
            cards, message = devices.inventory()
            self.assertEqual(cards, [dict(name='Apple M4 Pro', index=0, backend='metal')])
            self.assertEqual(message, '')
            for mode in ('auto', 'metal'):
                self.assertEqual(devices.plan(dict(backend=mode, strict=False)),
                                 ([('metal', 0), ('cpu', None)], []))
            self.assertEqual(devices.plan(dict(backend='metal', strict=True)), ([('metal', 0)], []))
            self.assertFalse(devices.plan(dict(backend='metal', strict=True, device=1))[0])
            metal.probe.assert_called_once_with()
            devices.inventory.cache_clear()
            metal.probe.return_value = (None, 'Metal 自检未通过')
            for mode in ('auto', 'metal'):
                self.assertEqual(devices.plan(dict(backend=mode, strict=False)),
                                 ([('cpu', None)], ['Metal 自检未通过']))
            self.assertEqual(devices.plan(dict(backend='metal', strict=True)), ([], ['Metal 自检未通过']))

    def test_mac_cpu_identity_and_thread_preference(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(devices, 'MACOS', True), \
                patch.object(devices, 'SETTINGS', Path(temp) / 'prefs.json'):
            self.assertEqual(devices.local_settings(), dict(backend='cpu', device=-1, threads=0))
            devices.save_settings(dict(backend='metal', threads=1))
            self.assertEqual(devices.local_settings(), dict(backend='metal', device=-1, threads=1))
            self.assertTrue(devices.options({'backend': 'metal'})['strict'])
            self.assertFalse(devices.options({})['strict'])
            devices.save_settings(dict(backend='cuda', device=1, threads=1))
            self.assertEqual(devices.local_settings(), dict(backend='cpu', device=-1, threads=1))
            with patch.object(devices, '_mac_hardware', return_value=''), \
                    patch.object(devices.platform, 'machine', return_value='arm64'):
                self.assertIn('arm64', devices.cpu_name())
            with patch.object(devices, '_mac_hardware', return_value='Apple M1'):
                self.assertEqual(devices.cpu_name(), 'Apple M1')

    def test_metal_runtime_failure_reports_actual_backend(self):
        import assembly_gpu
        metal = Mock()
        metal.probe.return_value = ('Apple M4', '')
        cfg = dict(rays=10, pixels=8, backend='metal', strict_backend=False)
        devices.inventory.cache_clear()
        self.addCleanup(devices.inventory.cache_clear)
        failure = RuntimeError('dispatch failed')
        with patch.object(devices, 'MACOS', True), patch.dict(sys.modules, metal_backend=metal), \
                patch.object(assembly_gpu, '_execute', side_effect=[failure, ('ok', {}), failure]) as run:
            details = {}
            self.assertEqual(assembly_gpu.run(cfg, [], [], prepared=[], details=details), ('ok',))
            self.assertEqual(details['requested_backend'], 'metal')
            self.assertEqual(details['compute_backend'], 'cpu')
            self.assertIsNone(details['gpu_device'])
            self.assertIn('dispatch failed', details['backend_note'])
            with self.assertRaisesRegex(RuntimeError, 'dispatch failed'):
                assembly_gpu.run(dict(cfg, strict_backend=True), [], [], prepared=[])
            self.assertEqual([call.args[4] for call in run.call_args_list], ['metal', 'cpu', 'metal'])

    def test_windows_device_selection_still_prefers_gpu(self):
        card = dict(index=0, cc=86, memory=8 * 2**30)
        with patch.object(devices, 'MACOS', False), patch.object(devices, 'inventory', return_value=([card], '')):
            queue, notes = devices.plan(dict(backend='auto', device=-1, strict=False))
            self.assertEqual(queue, [('optix', 0), ('cuda', 0), ('cpu', None)])
            self.assertEqual(notes, [])
            self.assertFalse(devices.plan(dict(backend='metal', strict=True))[0])
            self.assertEqual(devices.plan(dict(backend='metal', strict=False))[0], [('cpu', None)])

    def test_mac_device_dialog(self):
        import device_dialog as dialog
        import PyQt5
        metal = Mock()
        metal.probe.return_value = ('Apple M4', '')
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        devices.inventory.cache_clear()
        self.addCleanup(devices.inventory.cache_clear)
        with tempfile.TemporaryDirectory() as temp, patch.object(devices, 'MACOS', True), \
                patch.object(dialog, 'MACOS', True), patch.dict(sys.modules, metal_backend=metal), \
                patch.object(devices, 'SETTINGS', Path(temp) / 'prefs.json'), \
                patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            app = dialog.W.QApplication.instance() or dialog.W.QApplication([])
            dlg = dialog.DeviceDialog()
            self.assertEqual(dlg.mode.currentData(), 'cpu')
            self.assertEqual(dlg.mode.count(), 2)
            self.assertIn('Apple M4', dlg.status.text())
            dlg.mode.setCurrentIndex(dlg.mode.findData('metal'))
            self.assertIn('单精度', dlg.policy.text())
            dlg.save()
            self.assertIn('Metal', dialog.caption())
            metal.probe.return_value = (None, '模拟自检失败')
            dlg.refresh()
            metal.probe.cache_clear.assert_called_once_with()
            self.assertIn('模拟自检失败', dlg.status.text())
            dlg.reset()
            dlg.save()
            self.assertIn('CPU 高精度', dialog.caption())
            dlg.close()
            app.processEvents()

    def test_mac_uses_local_device_without_modifying_imported_backend(self):
        import assembly_studio as studio
        cfg = dict(materials=[dict(name='sample')], backend='cuda', gpu_device=2, strict_backend=True)
        job = studio.Job('simulate', cfg)
        preferences = dict(backend='metal', threads=1, device=-1)
        with patch.object(studio, 'MACOS', True), patch.object(devices, 'MACOS', True), \
                patch.object(devices, 'local_settings', return_value=preferences), \
                patch.object(devices, 'inventory', return_value=([dict(index=0)], '')), \
                patch.object(studio, 'warm_view'), patch('assembly.simulate', return_value=dict(parts=[{}])) as run:
            job.run()
        self.assertIsNone(job.problem)
        self.assertEqual(job.cfg['backend'], 'cuda')
        self.assertTrue(job.cfg['strict_backend'])
        self.assertFalse({'backend', 'gpu_device', 'strict_backend'} & run.call_args.args[0].keys())

    def test_shortcuts_and_menu_labels(self):
        action = Mock()
        with patch.object(ui, 'MACOS', True):
            self.assertEqual(ui.shortcut_hint('Ctrl+O / Ctrl+Shift+Z'), '⌘O / ⇧⌘Z')
            self.assertEqual(ui.menu_title('文件(&F)'), '文件')
            ui.bind_key(action, 'F5')
            keys = action.setShortcuts.call_args.args[0]
            self.assertEqual([key.toString(ui.QKeySequence.PortableText) for key in keys], ['Ctrl+R', 'F5'])
        with patch.object(ui, 'MACOS', False):
            self.assertEqual(ui.shortcut_hint('Ctrl+O'), 'Ctrl+O')
            self.assertEqual(ui.menu_title('文件(&F)'), '文件(&F)')
            ui.bind_key(action, 'F5')
            action.setShortcut.assert_called_once_with('F5')
