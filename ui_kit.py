"""Shared visual components for the RayLab desktop workspace."""

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W, QtSvg
from functools import lru_cache
from desktop_ui import FONT_STACK, NUMBER_FONT, shortcut_hint
from studio import Combo, Decimal, Integer, Canvas

Qt = C.Qt
INK, GREY, BLUE, GOLD, GREEN = '#1d3048', '#51667e', '#1262c5', '#ad5b07', '#087e67'
LINE = '#d4dce6'
STYLE = """
QWidget { color:#1d3048; font:13px $FONT_STACK; }
QMainWindow, QFrame#body, QDialog, QMessageBox, QMenu, QScrollArea, QStackedWidget {background:white;}
QFrame#brand {background:#122942;}
QFrame#tools {background:#fff;border-bottom:1px solid #bac8d7;}
QFrame#header,QFrame#pagebar{background:#f1f4f8;border-bottom:1px solid #d4dce6;}
QFrame#subbar {background:#fbfcfe;border-bottom:1px solid #d4dce6;}
QFrame#foot {background:#e9eff6; border-top:1px solid #c1cedd;}
QFrame#rule {background:#d4dce6;}
QFrame#section {background:#edf2f8; border-top:1px solid #dce4ee; border-bottom:1px solid #dce4ee;}
QSplitter::handle {background:#cbd5e1;}
QSplitter::handle:hover, QSplitter::handle:pressed {background:#5797e9;}
QMenuBar {background:transparent; color:#e3ebfa; spacing:0;}
QMenuBar::item {padding:6px 11px;background:transparent;}
QMenuBar::item:selected, QMenuBar::item:pressed {background:#2e4968;color:white;}
QMenu {border:1px solid #bccbdc;padding:5px 0;}
QMenu::separator {height:1px;background:#dce4ec;margin:4px 9px;}
QMenu::item {padding:6px 26px 6px 30px;}
QMenu::icon {padding-left:7px;}
QMenu::item:selected {background:#e4efff;color:#1056ad;}
QToolTip {padding:5px; color:#162b43; background:white; border:1px solid #b6c5d6;}
QToolButton,QPushButton {background:transparent; padding:4px 7px; border:1px solid transparent; border-radius:3px;}
QToolButton {font-size:12px; padding:3px 6px;}
QToolButton:checked,QPushButton:checked {background:#e6f0fd; color:#105eb9; border-color:#bad5f9;}
QToolButton:hover,QPushButton:hover {background:#e6f0fd;color:#135bae;border-color:#c4dafa;}
QToolButton:pressed,QPushButton:pressed {background:#cde2ff;}
QPushButton#mini {color:#155aa6;font-size:12px;padding:1px 5px;}
QPushButton#sub,QMessageBox QPushButton {background:#f7faff; color:#1557a0; border-color:#bfd2eb;}
QPushButton#sub:hover,QMessageBox QPushButton:hover {background:#e4f0fc;border-color:#6d9dd6;}
QPushButton#run {background:#1262c5;color:white;font-weight:bold;padding:7px 13px;border-color:#0e58b4;border-radius:4px;}
QPushButton#run:hover {background:#0755b8;}
QPushButton#run:pressed {background:#003e96;}
QPushButton#toggle {font-size:12px;padding:2px 5px;border-color:#cad5e1;}
QPushButton#toggle:checked {background:#e3f0ff;border-color:#91bdf2;color:#0e56a9;}
QPushButton:disabled,QPushButton#run:disabled,QToolButton:disabled,QMenu::item:disabled {color:#96a7bc;border-color:transparent;background:transparent;}
QTabBar::tab {background:transparent; padding:6px 13px; color:#4b6079; border-right:1px solid #d6dee8; border-top:2px solid transparent; border-bottom:1px solid #d4dce6;}
QTabBar::tab:selected {background:white;color:#125bb0; border-top:2px solid #1262c5; border-bottom:1px solid white; font-weight:bold;}
QTabBar::tab:!selected:hover {background:#e5edf7;}
QTabBar::close-button {width:0px;}
QTreeWidget, QTableWidget {background:white; border:0; outline:0; color:#283d57; selection-color:#114d93; selection-background-color:#dbeaff; alternate-background-color:#f7f9fc;}
QTreeWidget::item {height:26px; padding-left:1px;}
QTreeWidget::item:selected {background:#dcecff;color:#0c53a6;}
QTreeWidget::item:!selected:hover,QTableWidget::item:!selected:hover {background:#eff5fc;}
QHeaderView::section {background:#f1f4f8;color:#4a6380; font-size:12px; border:none; border-bottom:1px solid #d4dce6; padding:5px 8px;}
QAbstractSpinBox,QComboBox,QLineEdit {background:white;border:1px solid #c7d2df;border-radius:2px;min-height:24px;padding:0 6px;selection-background-color:#1868c5;}
QComboBox {padding:0 4px; font-size:12px;}
QAbstractSpinBox {font:14px '$NUMBER_FONT';}
QAbstractSpinBox:focus,QLineEdit:focus,QComboBox:focus {border:1px solid #3685e6; background:#f8fbff;}
QAbstractSpinBox:disabled,QLineEdit:disabled,QComboBox:disabled {background:#f5f7fb;color:#8d9caf;}
QComboBox::drop-down {width:18px;border:0;}
QComboBox QAbstractItemView {background:white;outline:0;border:1px solid #bfcde0;selection-background-color:#dbeaff;selection-color:#124a91;}
QScrollArea {border:none;}
QScrollBar:vertical {background:#f4f7fa;width:8px;}
QScrollBar:horizontal {background:#f4f7fa;height:8px;}
QScrollBar::handle {background:#c2cddd;min-height:20px;min-width:20px;border-radius:3px;}
QScrollBar::handle:hover {background:#92a8c3;}
QScrollBar::add-line, QScrollBar::sub-line {width:0;height:0;}
QScrollBar::add-page,QScrollBar::sub-page {background:none;}
QSlider::groove:horizontal {height:4px;background:#c4d0de;border-radius:2px;}
QSlider::sub-page:horizontal {background:#478ade;border-radius:2px;}
QSlider::handle:horizontal {width:11px;margin:-4px 0;background:#1262c5;border:1px solid #1057b2;border-radius:6px;}
QSlider::handle:horizontal:disabled {background:#c5d1de;border:1px solid #afc0d2;}
QProgressBar {border:0;background:#e3ebf5;border-radius:2px;}
QProgressBar::chunk {background:#1262c5;border-radius:2px;}
QLabel#notice {background:#fff7e8; padding:7px; color:#875417; font-size:12px; border-left:2px solid #edaf58;}
""".replace('$FONT_STACK', FONT_STACK).replace('$NUMBER_FONT', NUMBER_FONT)

# Each symbol has a contour, a shaded face, and an optional accent.
ART = {
    'new': ('M4 2h10l5 5v4M4 2v20h7M14 2v6h5M17 13v9M12.5 17.5h9', 'M4 2h10l5 5v4h-9v11H4z', 'M14 2v6h5z'),
    'logo': ('M2 17L10 3h4l8 14-10 5z M2 17l10-4 10 4M12 13V4', 'M2 17L10 3h2v10z', 'M12 22l10-5-10-4z'),
    'open': ('M2 18V5h8l2 2h8v4M2 19l3-9h17l-3 9z', 'M2 19l3-9h17l-3 9z', 'M2 9V5h8l2 2H2z'),
    'save': (
        'M3 3h14l4 4v14H3zM7 3v6h9V3M7 21v-8h10v8M10 16h4',
        'M3 3h4v6h9V3l5 4v14h-4v-8H7v8H3z',
        'M13 3h2v4h-2z',
    ),
    'import': (
        'M3 3h10l4 4v3M3 3v18h6M13 3v5h4M11 14l5-3 6 3v6l-6 3-5-3zM11 14l5 3 6-3M16 17v6',
        'M11 14l5-3 6 3v6l-6 3-5-3z',
        'M16 17l6-3v6l-6 3z',
    ),
    'export': ('M3 3h11l4 4v3M3 3v18h14v-3M13 3v5h5M9 14h13M18 10l4 4-4 4', 'M3 3h10v5H3z', ''),
    'cube': (
        'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10',
        'M3 7l9-5 9 5v10l-9 5-9-5z',
        'M12 12l9-5v10l-9 5z',
    ),
    'material': (
        'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
        'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5v5l-10 5-10-5z',
        'M12 17l10-5v5l-10 5z',
    ),
    'light': (
        'M8 16c0-3-3-3-3-8a7 7 0 0 1 14 0c0 5-3 5-3 8zM9 19h6M11 22h2M12 16v-5L9 8M12 11l3-3',
        'M8 16c0-3-3-3-3-8a7 7 0 0 1 14 0c0 5-3 5-3 8z',
        'M9 6q3-4 6 0z',
    ),
    'target': (
        'M2 8V3h5M17 3h5v5M22 16v5h-5M7 21H2v-5M6 6h12v12H6zM6 10h12M6 14h12M10 6v12M14 6v12',
        'M6 6h12v12H6z',
        'M10 10h4v4h-4z',
    ),
    'chip': (
        'M5 5h14v14H5zM9 9h6v6H9zM8 2v3M12 2v3M16 2v3M8 19v3M12 19v3M16 19v3M2 8h3M2 12h3M2 16h3M19 8h3M19 12h3M19 16h3',
        'M5 5h14v14H5z',
        'M9 9h6v6H9z',
    ),
    'fit': ('M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6M8 8h8v8H8z', 'M8 8h8v8H8z', ''),
    'cut': (
        'M5 10V6l7-4 7 4v4M5 14v4l7 4 7-4v-4M2 14l5-5h15l-5 5zM5 6l7 4 7-4M12 14v8',
        'M2 14l5-5h15l-5 5z',
        'M12 14h5l2-2v6l-7 4z',
    ),
    'ray': ('M2 17l8-7 4 4 8-8M2 17l8-2 5 4 7-4M2 17l4-9 7-5M2 20h5', '', ''),
    'candidate': (
        'M4 4h16v16H4zM8 8h.1M12 8h.1M16 8h.1M8 12h.1M16 12h.1M8 16h.1M12 16h.1M16 16h.1',
        'M4 4h16v16H4z',
        'M10 10h4v4h-4z',
    ),
    'compare': ('M9 4H2v16h7M15 4h7v16h-7M12 2v20M5 15l3-4M16 12l3-4', 'M2 4h7v16H2z', 'M15 4h7v16h-7z'),
    'map': ('M3 3h18v18H3zM3 9h18M3 15h18M9 3v18M15 3v18', 'M3 3h18v18H3z', 'M9 9h6v6H9z'),
    'plot': ('M3 3v17h18M5 15l4-6 5 3 6-8', 'M5 15l4-6 5 3 6-8v16H5z', ''),
    'run': ('M6 3v18l14-9z', 'M6 3v18l14-9z', ''),
    'stop': ('M5 5h14v14H5z', 'M5 5h14v14H5z', ''),
    'panel': ('M3 4h18v16H3zM10 4v16', 'M3 4h7v16H3z', ''),
    'right': ('M3 4h18v16H3zM14 4v16', 'M14 4h7v16h-7z', ''),
    'bottom': ('M3 4h18v16H3zM3 14h18', 'M3 14h18v6H3z', ''),
    'focus': ('M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6', '', ''),
    'file': ('M5 2h9l5 5v15H5zM14 2v6h5M9 12h6M9 16h4', 'M5 2h9v6h5v14H5z', ''),
    'eye': ('M2 12q10-15 20 0-10 15-20 0zM9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0', '', 'M10 10h4v4h-4z'),
    'off': ('M3 3l18 18M4 9l-2 3q6 9 13 7M9 5q7-2 13 7l-3 4', '', ''),
    'grid': ('M3 3h18v18H3zM3 9h18M3 15h18M9 3v18M15 3v18', '', ''),
    'solo': (
        'M2 12l10-6 10 6-10 6zM12 2v2M12 20v2M2 7l3 1M2 17l3-1M22 7l-3 1M22 17l-3-1',
        'M2 12l10-6 10 6-10 6z',
        '',
    ),
    'down': ('M6 9l6 6 6-6', '', ''),
    'more': ('M8 5l7 7-7 7', '', ''),
    'up': ('M6 15l6-6 6 6', '', ''),
    'search': ('M3 10a7 7 0 1 0 14 0 7 7 0 1 0-14 0M15 15l6 6', '', ''),
    'log': ('M3 4h18v16H3zM6 9l3 3-3 3M12 15h5', '', ''),
    'power': (
        'M10 3a9 9 0 1 0 11 11H10zM14 2v8h8a10 10 0 0 0-8-8',
        'M10 3a9 9 0 1 0 11 11H10z',
        'M14 2v8h8a10 10 0 0 0-8-8',
    ),
    'bars': (
        'M3 21h18M5 17v-6h3v6zM11 17V5h3v12zM17 17V8h3v9z',
        'M5 17v-6h3v6zM11 17V5h3v12zM17 17V8h3v9z',
        '',
    ),
    'pin': ('M9 3h10M10 3l-1 7-4 3v2h14v-2l-4-3 1-7M12 15v7', 'M10 3l-1 7-4 3v2h14v-2l-4-3 1-7z', ''),
    'warn': ('M12 3L2 21h20zM12 9v5M12 17v.2', 'M12 3L2 21h20z', ''),
    'check': ('M4 12l5 5L20 6', '', ''),
    'undo': ('M9 4L3 10l6 6M3 10h10q7 0 7 9', '', ''),
    'redo': ('M15 4l6 6-6 6M21 10H11q-7 0-7 9', '', ''),
    'pop': ('M14 3h7v7M21 3L10 14M19 14v6H4V5h6', '', ''),
}
TINT = {
    'open': ('#9f641b', '#ffe4a4', '#f8bd50'),
    'light': ('#a66109', '#ffe7a1', '#ffaa1c'),
    'cut': ('#1e6998', '#a9e3fb', '#6eb9f2'),
    'material': ('#155792', '#c5e5ff', '#79c0fa'),
    'target': ('#087769', '#b5f2ea', '#39c5ad'),
    'chip': ('#325793', '#d4e5ff', '#7c9ce7'),
    'compare': ('#245894', '#cbe1fd', '#65c8ba'),
    'candidate': ('#5d4db0', '#e2dfff', '#9181df'),
    'logo': ('#eff7ff', '#40adff', '#66decf'),
    'warn': ('#a35d0c', '#ffe8b0', '#fbbc3d'),
}


@lru_cache(None)
def icon(name, color=None):
    path, face, detail = ART[name]
    stroke, fill, accent = TINT.get(name, ('#235b98', '#cde6ff', '#70aef2'))
    if color:
        stroke, fill, accent = color, color + '', color
    opacity = '1' if not color or name in ('run', 'stop') else '.16'
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
    <path fill="{fill}" fill-opacity="{opacity}" d="{face}"/><path fill="{accent}" fill-opacity="{opacity}" d="{detail}"/>
    <path fill="none" stroke="{stroke}" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round" d="{path}"/></svg>"""
    pm = G.QPixmap(96, 96)
    pm.fill(Qt.transparent)
    painter = G.QPainter(pm)
    QtSvg.QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    obj = G.QIcon(pm)
    obj.addPixmap(pm, G.QIcon.Active)
    obj.addPixmap(pm, G.QIcon.Selected)
    return obj


def pict(name, size=16, color=None):
    w = W.QLabel()
    w.setPixmap(icon(name, color).pixmap(size, size))
    return w


def row(space=8):
    lay = W.QHBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(space)
    return lay


def panel(name='body', pad=(0, 0, 0, 0), space=0, horizontal=False):
    box = W.QFrame()
    box.setObjectName(name)
    lay = W.QHBoxLayout(box) if horizontal else W.QVBoxLayout(box)
    lay.setContentsMargins(*pad)
    lay.setSpacing(space)
    return box, lay


def label(text, size=13, color=GREY, weight=400, family=None):
    w = W.QLabel(text)
    w.setTextFormat(Qt.PlainText)
    if family == 'Segoe UI':
        family = NUMBER_FONT
    font = f"font-family:'{family}';" if family else ''
    w.setStyleSheet(f'font-size:{size}px;font-weight:{weight};color:{color};{font}')
    return w


def divider(vertical=False, height=26):
    w = W.QFrame()
    w.setObjectName('rule')
    if vertical:
        w.setFixedSize(1, height)
    else:
        w.setFixedHeight(1)
    return w


def make_button(text, callback=None, glyph=None, kind='', shortcut=None):
    w = W.QPushButton(text)
    w.setObjectName(kind)
    if glyph:
        w.setIcon(icon(glyph, 'white' if kind == 'run' else None))
    if callback:
        w.clicked.connect(callback)
    if shortcut:
        w.setShortcut(shortcut)
    w.setCursor(Qt.PointingHandCursor)
    return w


def tool(name, tip, fn=None, text='', large=False, color=None):
    w = W.QToolButton()
    tip = shortcut_hint(tip)
    size = 24 if large else 16
    w.setIcon(icon(name, color))
    w.setIconSize(C.QSize(size, size))
    w.setToolTip(tip)
    w.setAccessibleName(text or tip)
    if text:
        w.setText(text)
        w.setToolButtonStyle(Qt.ToolButtonTextUnderIcon if large else Qt.ToolButtonTextBesideIcon)
    if large:
        w.setFixedSize(66, 54)
    else:
        w.setFixedHeight(26)
    if not text:
        w.setFixedWidth(26)
    if fn:
        w.clicked.connect(fn)
    w.setCursor(Qt.PointingHandCursor)
    return w


def choice(options, width=100):
    w = Combo(options)
    w.setFixedWidth(width)
    return w


def note(text, warning=False):
    w = label(text, 12)
    if warning:
        w.setStyleSheet('')
        w.setObjectName('notice')
    w.setWordWrap(True)
    w.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
    return w


def split(orient):
    s = W.QSplitter(orient)
    s.setChildrenCollapsible(False)
    s.setHandleWidth(3)
    s.setOpaqueResize(False)
    return s


def small_label(text, size=12, color=GREY):
    w = label(text, size, color)
    w.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
    return w


def bar(title, symbol):
    box, r = panel('header', (11, 0, 6, 0), 7, True)
    box.setFixedHeight(34)
    r.addWidget(pict(symbol, 16))
    r.addWidget(label(title, 13, INK, 600))
    r.addStretch()
    return box, r


class Group(W.QFrame):
    """Collapsible property group. The editors themselves keep ownership of state."""

    def __init__(self, name):
        super().__init__()
        v = W.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        header, layout = panel('section', (6, 0, 8, 0), 2, True)
        header.setFixedHeight(29)
        toggle = make_button(name)
        toggle.setIcon(icon('down', GREY))
        toggle.setStyleSheet('text-align:left; font-size:12px; font-weight:bold; padding:0;')
        layout.addWidget(toggle, 1)
        self.head = layout
        v.addWidget(header)
        box, self.area = panel('body', (12, 9, 12, 10), 6)
        v.addWidget(box)

        def flip():
            box.setVisible(box.isHidden())
            toggle.setIcon(icon('more' if box.isHidden() else 'down', GREY))

        toggle.clicked.connect(flip)
