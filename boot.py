"""Windowed launch with a local error log. The self-test never shows a window."""
import os
from pathlib import Path
import sys
import traceback

if sys.platform == 'darwin':
    sys.dont_write_bytecode = True

from app_paths import APP_DIR, DIALOG_DIR, USER_DIR, WORK_DIR

TEST = '--self-test' in sys.argv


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
        'open_enabled': win.open_button.isEnabled(),
        'import_enabled': win.import_button.isEnabled(),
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
