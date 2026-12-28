"""Non-modal version and GitHub update controls shared by both desktop windows."""
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from app_paths import APP_VERSION, WORK_DIR
from desktop_ui import MACOS
import github_updates as github


def _worker(messages, cancelled, release, directory):
    # The window may close during a request. Never touch a Qt object from here.
    try:
        if release is None:
            result = github.check_update(APP_VERSION)
        else:
            def progress(received, total):
                messages.put(('progress', (received, total)))
            result = github.download_update(release, directory, progress, cancelled.is_set)
    except github.UpdateCancelled:
        messages.put(('cancelled', None))
    except github.UpdateError as exc:
        messages.put(('error', str(exc)))
    except Exception:
        messages.put(('error', '无法连接 GitHub，请稍后重试。' if release is None
                      else '下载失败，请检查网络、下载目录和剩余空间。'))
    else:
        messages.put(('done', result))


class UpdateDialog(W.QDialog):
    """Start network requests only from a desktop entry point or a user action."""

    def __init__(self, parent, *, settings_path=None):
        super().__init__(parent)
        self.setWindowTitle('关于 RayLab')
        self.setAttribute(C.Qt.WA_QuitOnClose, False)
        self.setFixedWidth(468)
        self.settings = C.QSettings(str(settings_path or WORK_DIR / 'updates.ini'), C.QSettings.IniFormat)
        self.release = self.downloaded = self.task = None
        self._buttons = []
        self._cancelled = Event()
        W.QApplication.instance().aboutToQuit.connect(self._cancelled.set)
        self._messages = SimpleQueue()
        self._poll = C.QTimer(self)
        self._poll.timeout.connect(self._receive)
        self._automatic = C.QTimer(self)
        self._automatic.setSingleShot(True)
        self._automatic.timeout.connect(self._auto_check)

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        brand = W.QHBoxLayout()
        name = W.QLabel('RayLab')
        name.setStyleSheet('font-size:24px; font-weight:600; color:#123962')
        brand.addWidget(name)
        self.version = W.QLabel('v' + APP_VERSION)
        self.version.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.version.setStyleSheet('font-size:14px; color:#155da9')
        brand.addWidget(self.version)
        brand.addStretch()
        layout.addLayout(brand)
        engines = 'Metal GPU（M4 及更新芯片） / CPU 高精度' if MACOS else 'OptiX 9 / CUDA / 多线程 CPU'
        description = W.QLabel(f'非序列蒙特卡洛光线追迹  ·  光学仿真工作台\n{engines}\n当前材料参数未经实测标定。')
        description.setStyleSheet('color:#51667e; font-size:12px')
        description.setFixedHeight(description.sizeHint().height())
        layout.addWidget(description)
        line = W.QFrame()
        line.setFrameShape(W.QFrame.HLine)
        line.setStyleSheet('color:#d5e0ec')
        layout.addWidget(line)

        self.status = W.QLabel('可从 GitHub 检查 RayLab 的新版本。')
        self.status.setTextFormat(C.Qt.PlainText)
        self.status.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(self.status.fontMetrics().lineSpacing() * 2 + 4)
        layout.addWidget(self.status)
        self.progress = W.QProgressBar()
        self.progress.setFixedHeight(7)
        self.progress.setTextVisible(False)
        self.progress.setStyleSheet('QProgressBar {border:0; background:#e9eff6;}'
                                    'QProgressBar::chunk {background:#1466c4;}')
        self.progress.hide()
        layout.addWidget(self.progress)
        self.auto_check = W.QCheckBox('启动时自动检查更新')
        self.auto_download = W.QCheckBox('有新版时自动下载安装包到「下载」文件夹')
        for control, key, default in ((self.auto_check, 'check', True),
                                      (self.auto_download, 'download', False)):
            control.setChecked(self.settings.value(key, default, type=bool))
            layout.addWidget(control)
        self.auto_download.setEnabled(self.auto_check.isChecked())
        self.auto_check.toggled.connect(self._preferences)
        self.auto_download.toggled.connect(self._preferences)
        note = '包含预发布版。' if '-' in APP_VERSION else ''
        hint = W.QLabel(note + '下载后会校验 SHA-256，安装由你确认。')
        hint.setStyleSheet('font-size:12px; color:#51667e')
        hint.setWordWrap(True)
        layout.addWidget(hint)

        actions = W.QHBoxLayout()
        actions.setSpacing(6)
        self.page = W.QPushButton('GitHub 发布页')
        self.page.clicked.connect(self._open_page)
        actions.addWidget(self.page)
        actions.addStretch()
        self.check = W.QPushButton('检查更新')
        self.check.setObjectName('sub')
        self.check.clicked.connect(self.check_now)
        actions.addWidget(self.check)
        self.download = W.QPushButton('下载并校验')
        self.download.setObjectName('run')
        self.download.clicked.connect(self._download_action)
        self.download.hide()
        actions.addWidget(self.download)
        close = W.QPushButton('关闭')
        close.clicked.connect(self.close)
        actions.addWidget(close)
        layout.addLayout(actions)

    def version_button(self, parent, dark=False):
        button = W.QToolButton(parent)
        button.setCursor(C.Qt.PointingHandCursor)
        button.setAccessibleName('关于 RayLab 与软件更新')
        button.clicked.connect(self.present)
        self._buttons.append((button, dark))
        self._refresh_buttons()
        return button

    def _refresh_buttons(self):
        for button, dark in self._buttons:
            suffix = ''
            if self.downloaded:
                suffix = ' · 已下载'
            elif self.release:
                suffix = ' · 有新版'
            button.setText('v' + APP_VERSION + suffix)
            button.setToolTip('查看版本与更新' if not self.release else f'查看新版 v{self.release.version}')
            fg, bg = ('#bed6ef', '#244260') if dark else ('#315e89', '#eaf2fb')
            if suffix:
                fg, bg = ('#aeffdf', '#145144') if dark else ('#076752', '#daf6ed')
            button.setStyleSheet(
                f'QToolButton {{color:{fg};background:{bg};font-size:12px;padding:2px 7px;'
                f'border-radius:4px;}} QToolButton:hover {{border:1px solid {fg};}}')

    def present(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _preferences(self):
        auto = self.auto_check.isChecked()
        self.auto_download.setEnabled(auto)
        self.settings.setValue('check', auto)
        self.settings.setValue('download', self.auto_download.isChecked())
        self.settings.sync()
        if self.sender() is self.auto_check:
            self.start_automatic()
        elif (auto and self.auto_download.isChecked() and self.task is None and self.release
              and self.release.download_url and not self.downloaded):
            self._start(self.release)

    def start_automatic(self):
        self._automatic.stop()
        if self.auto_check.isChecked():
            self._automatic.start(2000)

    def _auto_check(self):
        if self.auto_check.isChecked() and self.task is None:
            self._start()

    def check_now(self):
        self.present()
        if self.task is None:
            self._start()

    def _start(self, release=None):
        self._automatic.stop()
        directory = None
        if release:
            folder = C.QStandardPaths.writableLocation(C.QStandardPaths.DownloadLocation)
            if not folder:
                self.status.setText('找不到下载文件夹，请从 GitHub 发布页手动下载。')
                return
            directory = Path(folder)
        self.task = 'download' if release else 'check'
        self._cancelled.clear()
        self.check.setEnabled(False)
        self.download.setVisible(bool(release))
        self.download.setText('取消下载')
        self.progress.setRange(0, 0)
        self.progress.show()
        self.adjustSize()
        self.status.setText(f'正在下载 {release.filename}…' if release else '正在从 GitHub 检查更新…')
        self._poll.start(100)
        # Let a cancelled download remove its temporary file on application exit.
        Thread(target=_worker, args=(self._messages, self._cancelled, release, directory),
               name='RayLab update', daemon=release is None).start()

    def _receive(self):
        while True:
            try:
                event, value = self._messages.get_nowait()
            except Empty:
                return
            if event == 'progress':
                received, total = value
                if total and not self._cancelled.is_set():
                    self.progress.setRange(0, 100)
                    self.progress.setValue(received * 100 // total)
                    self.status.setText(f'正在下载 v{self.release.version}   ·   {received / 2**20:.1f} / '
                                        f'{total / 2**20:.1f} MB   ·   {self.progress.value()}%')
                continue
            self._poll.stop()
            self.progress.hide()
            checking = self.task == 'check'
            self.task = None
            self.check.setEnabled(True)
            self.download.setEnabled(True)
            if self.auto_check.isChecked():
                self._automatic.start(24 * 60 * 60 * 1000)
            if event == 'error':
                self.status.setText(value)
            elif event == 'cancelled':
                self.status.setText('已取消下载。')
            elif checking:
                if self.release != value or (self.downloaded and not self.downloaded.is_file()):
                    self.downloaded = None
                self.release = value
                if not value:
                    self.status.setText('当前已是最新版本。')
                elif not value.download_url:
                    self.status.setText(f'发现新版 v{value.version}。请在发布页查看可用的安装包。')
                elif not self.downloaded:
                    self.status.setText(f'发现新版 v{value.version}，安装包大小约 {value.size / 2**20:.1f} MB。')
            else:
                self.downloaded = value
            if self.downloaded and event == 'done':
                self.status.setText(f'{self.downloaded.name} 已通过校验。\n请先保存工程并退出 RayLab，再打开安装包。')
            self.download.setToolTip(str(self.downloaded or ''))
            self.download.setVisible(bool(self.release and self.release.download_url))
            self.download.setText('显示下载文件夹' if self.downloaded else '下载并校验')
            self._refresh_buttons()
            self.adjustSize()
            if (checking and event == 'done' and self.release and self.release.download_url
                    and not self.downloaded and self.auto_check.isChecked() and self.auto_download.isChecked()):
                self._start(self.release)
            return

    def _download_action(self):
        if self.task == 'download':
            self._cancelled.set()
            self.download.setEnabled(False)
            self.status.setText('正在取消下载…')
        elif self.downloaded:
            if self.downloaded.is_file():
                G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.downloaded.parent)))
            else:
                self.downloaded = None
                self.download.setText('下载并校验')
                self.status.setText('安装包已移走，可重新下载。')
                self._refresh_buttons()
        elif self.task is None and self.release:
            self._start(self.release)

    def _open_page(self):
        url = self.release.page_url if self.release else github.RELEASES_URL
        if not G.QDesktopServices.openUrl(C.QUrl(url)):
            self.status.setText(f'请在浏览器中打开 {url}')
