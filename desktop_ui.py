"""Platform conventions shared by the Qt workbench and the basic simulator."""

from PyQt5.QtGui import QKeySequence
from compute_device import MACOS

TEXT_FONT = 'PingFang SC' if MACOS else 'Microsoft YaHei UI'
NUMBER_FONT = 'Helvetica Neue' if MACOS else 'Segoe UI'
FONT_STACK = (
    "'PingFang SC','Heiti SC','Helvetica Neue'" if MACOS
    else "'Microsoft YaHei UI','Microsoft YaHei','Segoe UI'"
)
REDO_KEY = 'Ctrl+Shift+Z' if MACOS else 'Ctrl+Y'
RUN_HINT = '⌘R' if MACOS else 'F5'


def shortcut_hint(text):
    # Keep portable Qt key sequences intact, localize only their visible text.
    if not MACOS:
        return text
    return (text.replace('Ctrl+Shift+', '⇧⌘').replace('Ctrl+Alt+', '⌥⌘')
                .replace('Ctrl+', '⌘').replace('Ctrl + Shift + ', '⇧⌘')
                .replace('Ctrl + ', '⌘'))


def bind_key(action, key):
    if MACOS and key == 'F5':
        action.setShortcuts([QKeySequence('Ctrl+R'), QKeySequence('F5')])
    else:
        action.setShortcut(key)


def menu_title(title):
    return title.split('(&', 1)[0] if MACOS else title
