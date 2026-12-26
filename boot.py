"""Windowed launch with a local error log. The self-test never shows a window."""
import os
from pathlib import Path
import sys
import traceback

if sys.platform == 'darwin':
    sys.dont_write_bytecode = True

from app_paths import APP_DIR, DIALOG_DIR, USER_DIR, WORK_DIR

TEST = '--self-test' in sys.argv


def check_project_materials(win):
    """Check the installed files without importing into a user's personal library."""
    from tempfile import TemporaryDirectory
    from material_import_dialog import MaterialImportDialog
    from material_library import load_library, save_library
    from materials_dialog import MaterialDialog, PRESETS, PUBLIC, PUBLIC_GROUPS
    from open_materials import CATALOG, DEFAULT_RGB
    from optical_sampling_dialog import OpticalSamplingDialog
    from project_dialog import NewProjectDialog
    from project_templates import create_project
    from raylab_ai import project

    with TemporaryDirectory(dir=WORK_DIR) as tmp:
        folder = Path(tmp)
        if NewProjectDialog(win).template() != 'blank':
            return False
        cfg = create_project('plate', directory=folder)
        dialog = MaterialDialog(cfg, 0, win)
        sample = CATALOG['pmma-mitsubishi']
        dialog.tree.setCurrentItem(dialog.items['public', sample.name])
        cfg['materials'][0] = dialog.values()
        if cfg['materials'][0]['spectral'] != sample.material()['spectral']:
            return False
        project.check(cfg)
        preview = OpticalSamplingDialog(sample, DEFAULT_RGB, dialog)
        if preview.wavelengths() != DEFAULT_RGB:
            return False
        for ext in ('json', 'csv'):
            path = folder / ('materials.' + ext)
            save_library(path, PUBLIC)
            if load_library(path) != PUBLIC:
                return False
        imported = MaterialImportDialog(load_library(path), {}, path, dialog)
        return (len(PUBLIC) == 47 and len(PUBLIC_GROUPS['光学塑料']) == 16 and
                len(PRESETS) == 15 and imported.selected_entries() == PUBLIC)


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(DIALOG_DIR)
    os.environ['MPLCONFIGDIR'] = str(WORK_DIR / 'mpl')
    # PyQt5's qt.conf can lose non-ASCII characters in Windows paths, including venvs.
    plugins = APP_DIR/'runtime'/'Lib'/'site-packages'/'PyQt5'/'Qt5'/'plugins'
    if plugins.is_dir():
        os.environ['QT_PLUGIN_PATH'] = str(plugins)
        os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(plugins/'platforms')
    elif sys.platform == 'win32':
        import PyQt5
        qt_plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        if qt_plugins.is_dir():
            os.environ.setdefault('QT_PLUGIN_PATH', str(qt_plugins))
    if plugins.is_dir() or USER_DIR != APP_DIR:
        os.environ['NUMBA_CACHE_DIR'] = str(WORK_DIR / 'numba')
    if '--metal-self-test' in sys.argv:
        import json
        from metal_backend import benchmark
        print(json.dumps(benchmark(), ensure_ascii=False, indent=2))
        return
    cocoa_test = TEST and sys.platform == 'darwin' and os.environ.get('QT_QPA_PLATFORM') == 'cocoa'
    if TEST and not cocoa_test:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from assembly_studio import W, MainWindow, main as begin
    if not TEST:
        return begin()
    import json
    app = W.QApplication([])
    app.setStyle('Fusion')
    win = MainWindow()
    if cocoa_test:
        if app.platformName() != 'cocoa':
            raise RuntimeError('Cocoa 初始化失败')
    else:
        win.show()
    for page in range(win.pages.count()):
        win.pages.setCurrentIndex(page)
        app.processEvents()
        if win.documents.currentIndex() != page:
            raise RuntimeError('无法切换工作页')
    report = {
        'empty_workspace': win.project is None and win.worker is None and not win.failed,
        'new_enabled': win.new_button.isEnabled() and win.new_action.isEnabled(),
        'start_page': not win.start_page.isHidden() and win.start_page.new_button.isEnabled(),
        'open_enabled': win.open_button.isEnabled(),
        'import_enabled': win.import_button.isEnabled(),
        'materials_enabled': win.material_button.isEnabled() and win.material_action.isEnabled(),
        'offline_materials_and_project': check_project_materials(win),
        'run_disabled': not win.run_button.isEnabled(),
        'save_disabled': not win.save_button.isEnabled(),
    }
    if not all(report.values()):
        raise RuntimeError(f'工作台启动检查未通过 {report}')
    win.close()
    (WORK_DIR/'startup.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        detail = traceback.format_exc()
        log = WORK_DIR / 'startup-error.log'
        try:
            log.write_text(detail, encoding='utf-8')
        except OSError:
            pass
        if os.name == 'nt' and not TEST:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, f'启动失败，请查看 {log}。\n'+detail[-400:], '光迹 RayLab', 16)
        elif sys.stderr is not None:
            sys.stderr.write(detail)
        sys.exit(1)
