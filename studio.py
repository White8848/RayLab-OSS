"""光迹 RayLab • Qt optical simulation workspace. Start with python studio.py."""
import json
import os
from pathlib import Path
import sys
from threading import Event
import traceback

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W, QtSvg
import numpy as np
from matplotlib.figure import Figure
from scene import DEFAULTS, validate, build_mesh
from portable_trace import TraceCancelled
from desktop_ui import MACOS, FONT_STACK, NUMBER_FONT, RUN_HINT, bind_key, menu_title, shortcut_hint
from app_paths import APP_VERSION
from update_dialog import UpdateDialog
from studio_plot import Canvas, draw_map, draw_paths, draw_profile, coord, CYAN, GOLD, BG, VIEW_BG

Qt = C.Qt
BLUE = '#1262c5'
GREY = '#4c6179'
INK = '#1d3048'
MODES = {'reflector': '锥形反射杯', 'glass': '玻璃导光柱', 'free': '自由空间', 'stl': 'STL 镜面模型'}
ENGINES = {'auto': '自动选择', 'optix': 'OptiX', 'cuda': 'CUDA', 'cpu': 'CPU'}
if MACOS:
    ENGINES = {'auto': '自动选择（CPU）', 'cpu': '多线程 CPU'}
STYLE = """
QWidget { color:#1d3048; font:12px $FONT_STACK; }
QMainWindow, QMenu, QDialog, QMessageBox, QScrollArea, QFrame#parameters,
QFrame#rail, QFrame#field, QFrame#head, QFrame#box, QFrame#summary { background:white; }
QFrame#rail { border-right:1px solid #c3cedc; }
QFrame#head { border-bottom:1px solid #c5cfda; }
QFrame#foot { background:#f1f4f8; border-top:1px solid #d4dce6; }
QFrame#rule { background:#d4dce6; }
QFrame#summary { border-top:1px solid #c2cedc; }
QFrame#section, QFrame#commands { background:#f1f4f8; border-bottom:1px solid #d4dce6; }
QScrollArea { border:0; }
QScrollBar:vertical { background:#f1f4f8; width:9px; }
QScrollBar::handle:vertical { background:#bdcbd9; min-height:36px; }
QScrollBar::handle:vertical:hover { background:#90a6bd; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical { background:none; }
QMenuBar { background:#f1f4f8; border-bottom:1px solid #d4dce6; }
QMenuBar::item { padding:5px 10px; background:transparent; }
QMenuBar::item:selected { background:#dae8fa; }
QMenu { background:white; padding:4px 0; border:1px solid #b9c7d5; }
QMenu::item { padding:6px 28px 6px 30px; }
QMenu::item:selected { background:#e5f0ff; color:#09458d; }
QMenu::separator { height:1px; background:#d4dce6; margin:3px 5px; }
QMenu::item:disabled { color:#98a5b3; }
QPushButton, QToolButton { padding:4px 8px; border:1px solid transparent; background:transparent; }
QPushButton:hover, QToolButton:hover, QPushButton#sub:hover { background:#e7f0fb; border-color:#aac8ed; }
QPushButton:pressed, QToolButton:pressed { background:#d7e8fc; }
QPushButton#run { background:#1262c5; color:white; padding:5px 14px; font-weight:bold; }
QPushButton#run:hover { background:#0c51a6; }
QPushButton:disabled, QToolButton:disabled, QPushButton#run:disabled { background:#f1f4f8; color:#8494a6; }
QPushButton#sub { background:white; border-color:#c4d0de; padding:3px 8px; }
QPushButton#sub:hover { border-color:#79a7df; background:#edf5ff; }
QPushButton::menu-indicator { image:none; }
QPushButton#category { text-align:left; background:#f1f4f8; border:none;
                        border-bottom:1px solid #d4dce6; border-top:1px solid #d4dce6;
                        color:#263f5d; padding:2px 9px; font-weight:bold; }
QPushButton#category:hover { background:#e6eef8; }
QCheckBox { spacing:5px; }
QAbstractSpinBox,QComboBox,QLineEdit { border:1px solid #c8d3e0; background:white;
        padding:1px 6px; min-height:22px; selection-background-color:#1262c5; selection-color:white; }
QAbstractSpinBox, QAbstractSpinBox QLineEdit { font:13px '$NUMBER_FONT'; }
QAbstractSpinBox:focus,QLineEdit:focus,QComboBox:focus { border-color:#1262c5; }
QComboBox::drop-down { border:none; width:20px; }
QComboBox::down-arrow { image:none; }
QComboBox QAbstractItemView { background:white; border:1px solid #a4b6ca; padding:2px;
                             selection-background-color:#dcecff; selection-color:#114478; outline:none; }
QTabWidget#pages::pane { border:0; border-top:1px solid #cbd7e5; background:white; }
QTabWidget#pages QTabBar { background:#f1f4f8; }
QTabWidget#pages QTabBar::tab { padding:7px 19px; color:#415571; background:#f1f4f8;
                              border-right:1px solid #d4dce6; border-top:2px solid transparent; }
QTabWidget#pages QTabBar::tab:selected { color:#1059b2; background:white;
                                       border-top-color:#1262c5; font-weight:bold; }
QTabWidget#pages QTabBar::tab:!selected:hover { background:#e4edfa; }
QToolTip { background:#fffef6; color:#1d3048; border:1px solid #b6c7d8; padding:5px; }
QMessageBox QPushButton { border:1px solid #bccada; background:#f5f8fc; min-width:64px; }
QProgressBar { background:#e9eff5; border:none; }
QProgressBar::chunk { background:#1262c5; }
""".replace('$FONT_STACK', FONT_STACK).replace('$NUMBER_FONT', NUMBER_FONT)
SYMBOLS = {
    'chevron_down': 'M5 9l7 7 7-7',
    'chevron_right': 'M9 5l7 7-7',
    'logo': 'M3 6 11 3 21 9 13 12z M3 11l10 6 8-3 M3 16l10 6 8-3 M13 12v10',
    'new': 'M14 2H5v20h14V7z M14 2v6h5 M8 14h8 M12 10v8',
    'open': 'M3 18V5h7l2 2h9v3 M2 19l3-9h17l-3 9z',
    'save': 'M4 3h13l4 4v14H3V3z M7 3v6h9V3 M7 21v-8h10v8',
    'export': 'M12 3v13 M7 11l5 5 5-5 M4 16v5h16v-5',
    'run': 'M6 3v18l14-9z',
    'stop': 'M5 5h14v14H5z',
    'light': 'M12 2v2 M12 20v2 M2 12h2 M20 12h2 M5 5l1 1 M18 18l1 1 M5 19l1-1 M18 6l1-1 M7 12a5 5 0 1 0 10 0a5 5 0 1 0 -10 0',
    'optic': 'M3 17l9-14 9 14z M1 10l11 4 11-5 M12 14v7',
    'target': 'M4 9V4h5 M15 4h5v5 M4 15v5h5 M15 20h5v-5 M12 8v8 M8 12h8',
    'chip': 'M5 5h14v14H5z M9 9h6v6H9z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M19 9h3 M2 15h3 M19 15h3',
    'cube': 'M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5 M12 12v10',
    'map': 'M3 3h18v18H3z M9 3v18 M15 3v18 M3 9h18 M3 15h18',
    'plot': 'M3 3v17h18 M4 15l5-4 4 2 7-8',
    'power': 'M10 3a9 9 0 1 0 11 11H10z M14 2v8h8a10 10 0 0 0-8-8',
    'reset': 'M3 10a9 9 0 1 1 1 7 M3 4v6h6',
}


def icon(name, color='#36567b'):
    solid = color if name in ('run', 'stop') else 'none'
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{SYMBOLS[name]}" stroke="{color}" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" fill="{solid}"/></svg>'
    pm = G.QPixmap(72, 72)
    pm.fill(Qt.transparent)
    painter = G.QPainter(pm)
    QtSvg.QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return G.QIcon(pm)


def pict(name, size=17, color=CYAN):
    txt = W.QLabel()
    txt.setPixmap(icon(name, color).pixmap(size, size))
    return txt


def label(text, size=12, color=GREY, weight=400, family=None):
    obj = W.QLabel(text)
    obj.setTextFormat(Qt.PlainText)
    if family == 'Segoe UI':
        family = NUMBER_FONT
    family = f"font-family:'{family}';" if family else ''
    obj.setStyleSheet(f'font-size:{size}px;color:{color};font-weight:{weight};{family}')
    return obj


def make_button(title, callback=None, glyph=None, kind='', shortcut=None):
    obj = W.QPushButton(title)
    obj.setObjectName(kind)
    if glyph:
        obj.setIcon(icon(glyph, '#ffffff' if kind == 'run' else '#245c9e'))
        obj.setIconSize(C.QSize(16, 16))
    obj.setCursor(Qt.PointingHandCursor)
    if callback:
        obj.clicked.connect(callback)
    if shortcut:
        obj.setShortcut(shortcut)
        obj.setToolTip(shortcut_hint(f'{title.strip()}   {shortcut}'))
    return obj


def row(space=8):
    h = W.QHBoxLayout()
    h.setSpacing(space)
    h.setContentsMargins(0, 0, 0, 0)
    return h


def panel(name='box', pad=(15, 12, 15, 12), space=8, horizontal=False):
    box = W.QFrame()
    box.setObjectName(name)
    lay = W.QHBoxLayout(box) if horizontal else W.QVBoxLayout(box)
    lay.setContentsMargins(*pad)
    lay.setSpacing(space)
    return box, lay


def divider(vertical=False):
    line = W.QFrame()
    line.setObjectName('rule')
    if vertical:
        line.setFixedSize(1, 23)
    else:
        line.setFixedHeight(1)
    return line


class Combo(W.QComboBox):
    def __init__(self, entries):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        for key, title in entries.items():
            self.addItem(title, key)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, e):
        e.ignore()

    def paintEvent(self, e):
        super().paintEvent(e)
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(G.QPen(G.QColor(GREY), 1.35))
        x, y = self.width()-14, self.height()//2-1
        p.drawPolyline(G.QPolygon([C.QPoint(x-4, y-1), C.QPoint(x, y+3), C.QPoint(x+4, y-1)]))
        p.end()


class Decimal(W.QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()

    def textFromValue(self, value):
        return f'{value:.9f}'.rstrip('0').rstrip('.')


class Integer(W.QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class Worker(C.QThread):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg.copy()
        self.cancelled = Event()
        self.result = self.problem = None

    def run(self):
        try:
            from engine import simulate
            self.result = simulate(self.cfg, cancelled=self.cancelled.is_set)
        except TraceCancelled:
            self.cancelled.set()
        except Exception as e:
            self.problem = (str(e), traceback.format_exc())


class MainWindow(W.QMainWindow):
    def __init__(self, autorun=True, updates=None):
        super().__init__()
        self.updates = updates or UpdateDialog(self)
        if not G.QFontDatabase().families() and os.name == 'nt':
            # Qt's Windows offscreen platform may expose no system fonts.
            directory = Path(os.environ.get('WINDIR', r'C:\Windows'))/'Fonts'
            for name in ('msyh.ttc', 'msyhbd.ttc', 'segoeui.ttf', 'seguisb.ttf'):
                G.QFontDatabase.addApplicationFont(str(directory/name))
        self.setStyleSheet(STYLE)
        self.setWindowIcon(icon('logo', CYAN))
        self.setWindowTitle('光迹  RayLab    |    非序列光学仿真')
        self.setMinimumSize(980, 600)
        available = W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1380, available.width()-24), min(880, available.height()-65))
        self.preview_timer = C.QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.draw_scene)
        self.fields, self.lines, self.cards, self.losses = {}, {}, {}, {}
        self.worker = self.result = self.cfg = self.map_ax = self.view_ax = self.section_ax = None
        self.close_pending = False
        self.loading = True
        self.project_path = None
        self.saved = None
        self.dirty = False
        frame = W.QWidget()
        self.setCentralWidget(frame)
        layout = W.QVBoxLayout(frame)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.header())
        line = row(0)
        self.sidebar = self.parameters()
        line.addWidget(self.sidebar)
        line.addLayout(self.workspace(), 1)
        layout.addLayout(line, 1)
        layout.addWidget(self.footer())
        self.assign(DEFAULTS)
        self.draw_scene()
        self.autorun_timer = C.QTimer(self)
        self.autorun_timer.setSingleShot(True)
        self.autorun_timer.timeout.connect(self.start)
        if autorun:
            self.autorun_timer.start(100)

    def header(self):
        head, h = panel('head', (12, 0, 12, 0), 5, True)
        head.setFixedHeight(44)
        h.addWidget(pict('logo', 22))
        h.addWidget(label('基础算例', 13, INK, 600))
        self.version_button = self.updates.version_button(self)
        h.addWidget(self.version_button)
        h.addSpacing(8)
        h.addWidget(divider(True))
        self.project_actions = []
        self.menuBar().setNativeMenuBar(MACOS)
        file_menu = self.menuBar().addMenu(menu_title('文件(&F)'))
        view_menu = self.menuBar().addMenu(menu_title('视图(&V)'))
        solve_menu = self.menuBar().addMenu(menu_title('计算(&S)'))
        help_menu = self.menuBar().addMenu(menu_title('帮助(&H)'))

        def action(menu, title, callback, key=None, glyph=None):
            item = menu.addAction(title)
            if glyph:
                item.setIcon(icon(glyph, CYAN))
            if key:
                bind_key(item, key)
            item.triggered.connect(callback)
            return item

        for title, func, glyph, key in [('新建', self.new_project, 'new', 'Ctrl+N'),
                                         ('打开', self.open_project, 'open', 'Ctrl+O'),
                                         ('保存', self.save_project, 'save', 'Ctrl+S')]:
            a = action(file_menu, title + '方案', func, key, glyph)
            btn = W.QToolButton()
            btn.setDefaultAction(a)
            btn.setText(title)
            btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            btn.setIconSize(C.QSize(16, 16))
            btn.setToolTip(shortcut_hint(f'{title}方案   {key}'))
            self.project_actions.append(a)
            h.addWidget(btn)

        file_menu.addSeparator()
        self.export_menu = file_menu.addMenu('导出结果')
        self.export_menu.setIcon(icon('export', CYAN))
        for ext, desc in [('csv', '接收面照度'), ('png', '照度分布图'), ('json', '光通量统计')]:
            action(self.export_menu, f'{desc}   (*.{ext})', lambda _, e=ext: self.export_result(e))
        file_menu.addSeparator()
        action(file_menu, '关闭基础算例', self.close, 'Ctrl+W')
        for idx, title in enumerate(['三维模型', '照度分布', '中心截面']):
            action(view_menu, title, lambda _, i=idx: self.tabs.setCurrentIndex(i), f'Ctrl+{idx+1}')
        view_menu.addSeparator()
        action(view_menu, '复位三维视角', self.reset, 'Home', 'reset')
        self.inspect_action = action(view_menu, '显示模型属性', lambda checked: self.sidebar.setVisible(checked), 'Ctrl+I')
        self.inspect_action.setCheckable(True)
        self.inspect_action.setChecked(True)
        run_action = action(solve_menu, '运行仿真', self.start, 'F5', 'run')
        self.project_actions.append(run_action)
        self.stop_action = action(solve_menu, '停止仿真', self.stop, 'Esc', 'stop')
        self.stop_action.setEnabled(False)
        action(help_menu, '基础算例使用说明', self.help_dialog, 'F1')
        action(help_menu, '检查更新…', self.updates.check_now)
        action(help_menu, '关于 RayLab', self.updates.present).setMenuRole(W.QAction.AboutRole)
        h.addWidget(divider(True))
        self.run_button = make_button(f' 运行仿真   {RUN_HINT}', self.start, 'run', 'run')
        self.run_button.setMinimumWidth(115)
        h.addWidget(self.run_button)
        self.export = make_button(' 导出结果', None, 'export')
        self.export.setMenu(self.export_menu)
        h.addWidget(self.export)
        h.addStretch()
        self.badge = label('', 12, CYAN)
        h.addWidget(self.badge)
        return head

    def help_dialog(self):
        W.QMessageBox.information(self, '基础算例使用说明', shortcut_hint(
            f'在左侧设置光学元件、光源和接收面，按 {RUN_HINT} 运行，按 Esc 停止。内置模型随参数预览，'
            'STL 模型在计算时载入，坐标单位为 mm。\n\n'
            'Ctrl+1 打开三维模型，拖动旋转，右键拖动缩放，Home 复位。'
            '显示光线数量只影响预览。\n\n'
            'Ctrl+2 查看照度分布，移动鼠标读取像素值。Ctrl+3 查看中心截面。'
            '改动参数后，请重新运行以更新统计和导出结果。\n\n'
            '接收效率为接收光通量占发射光通量的比例。若截断量较大，可提高最大交互次数。'))

    def enable_export(self, enabled):
        self.export.setEnabled(enabled)
        self.export_menu.menuAction().setEnabled(enabled)

    def parameters(self):
        rail, outer = panel('rail', (0, 0, 0, 0), 0)
        rail.setFixedWidth(292)
        title, h = panel('section', (11, 0, 8, 0), 6, True)
        title.setFixedHeight(36)
        h.addWidget(pict('optic', 17))
        h.addWidget(label('模型属性', 13, INK, 600))
        h.addStretch()
        collapse = make_button('全部折叠')
        collapse.setToolTip('折叠或展开所有属性分组')
        h.addWidget(collapse)
        outer.addWidget(title)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content, groups = panel('parameters', (0, 0, 0, 0), 0)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        toggles = []
        v = None

        def group(name):
            nonlocal v
            header = make_button('', kind='category')
            header.setFixedHeight(28)
            header.setCheckable(True)
            section, v = panel('parameters', (12, 5, 9, 5), 3)

            def show(opened):
                header.setText('  ' + name)
                header.setIcon(icon('chevron_down' if opened else 'chevron_right', '#476585'))
                section.setVisible(opened)
                collapse.setText('全部折叠' if any(t.isChecked() for t in toggles) else '全部展开')
            toggles.append(header)
            header.toggled.connect(show)
            header.setChecked(True)
            groups.addWidget(header)
            groups.addWidget(section)

        def toggle_all():
            expand = not any(t.isChecked() for t in toggles)
            for t in toggles:
                t.setChecked(expand)
        collapse.clicked.connect(toggle_all)

        def add(key, name, unit='', kind=None, bounds=(0, 1e9), step=1, hint=''):
            box, r = panel('field', (0, 0, 0, 0), 6, True)
            text = label(name, 12, INK)
            text.setFixedWidth(94)
            r.addWidget(text)
            if isinstance(kind, dict):
                field = Combo(kind)
                field.currentIndexChanged.connect(self.changed)
            elif kind == 'file':
                field = W.QLineEdit()
                field.setPlaceholderText('选择模型文件')
                field.textChanged.connect(self.changed)
            else:
                field = Integer() if kind == int else Decimal()
                if kind != int:
                    field.setDecimals(9)
                field.setLocale(C.QLocale.c())
                field.setRange(*bounds)
                field.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
                field.setAlignment(Qt.AlignRight)
                field.setSingleStep(step)
                field.setKeyboardTracking(False)
                field.valueChanged.connect(self.changed)
                field.lineEdit().textEdited.connect(self.editing)
                field.editingFinished.connect(self.changed)
            field.setAccessibleName(name)
            field.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
            field.setMinimumWidth(50)
            field.setFixedHeight(25)
            r.addWidget(field, 1)
            if kind == 'file':
                r.addWidget(make_button('浏览', self.stl, kind='sub'))
            elif unit:
                u = label(unit, 12, GREY, family='Segoe UI')
                u.setFixedWidth(33)
                r.addWidget(u)
            if hint:
                box.setToolTip(hint)
            self.fields[key] = field
            self.lines[key] = box
            v.addWidget(box)
            return text

        group('光学元件')
        add('mode', '模型类型', kind=MODES)
        add('stl_path', 'STL 文件', kind='file', hint='镜面三角网格以 mm 为单位，置于光源和接收面之间。')
        add('z0', '起始位置 Z', 'mm')
        add('length', '轴向长度', 'mm')
        self.radius_title = add('r0', '入口半径', 'mm', step=.5)
        add('r1', '出口半径', 'mm', step=.5)
        add('reflectivity', '镜面反射率', bounds=(0, 1), step=.01, hint='0 为完全吸收，1 为理想镜面。')
        add('ior', '折射率', bounds=(1., 10.), step=.01)
        add('absorption', '吸收系数', '1/mm', step=.001)
        group('朗伯光源')
        add('flux', '总光通量', 'lm')
        add('source_radius', '发光面半径', 'mm', step=.1, hint='光源位于原点，朝 +Z 发光。半径为 0 时使用点光源。')
        add('angle', '发光半角', '°', bounds=(0, 90), hint='在给定半角内采样朗伯分布，保持总光通量。')
        group('接收面')
        add('height', '接收位置 Z', 'mm')
        add('width', '正方形边长', 'mm')
        add('pixels', '每边像素数', 'px', int, (3, 2048), 10)
        group('光线追迹')
        add('backend', '计算后端', kind=ENGINES)
        add('rays', '发射光线数', kind=int, bounds=(1, 100_000_000), step=100000)
        add('max_bounces', '最大交互次数', kind=int, bounds=(0, 64))
        add('seed', '随机种子', kind=int, bounds=(0, 2**31-1))
        groups.addStretch()
        return rail

    def workspace(self):
        body = W.QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.tabs = W.QTabWidget()
        self.tabs.setObjectName('pages')
        self.tabs.setDocumentMode(True)
        self.tabs.setIconSize(C.QSize(16, 16))
        self.tabs.setStyleSheet('QTabWidget#pages {background:#f1f4f8;}')
        body.addWidget(self.tabs, 1)

        def page(title, glyph):
            container, v = panel('box', (0, 0, 0, 0), 0)
            self.tabs.addTab(container, icon(glyph, CYAN), title)
            controls, h = panel('commands', (12, 0, 12, 0), 7, True)
            controls.setFixedHeight(38)
            v.addWidget(controls)
            fig = Canvas()
            fig.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
            v.addWidget(fig, 1)
            return fig, h

        self.view, r = page('三维模型', 'cube')
        r.addWidget(label('视角'))
        self.orientation = Combo({'iso':'轴测图', 'front':'正视图', 'top':'俯视图', 'side':'右视图'})
        self.orientation.setFixedWidth(93)
        self.orientation.activated.connect(self.set_orientation)
        r.addWidget(self.orientation)
        r.addWidget(make_button(' 复位', self.reset, 'reset', 'sub'))
        r.addWidget(divider(True))
        self.npaths = Combo({0:'隐藏光线', 32:'32 条', 96:'96 条', 128:'128 条'})
        self.npaths.setToolTip('光路预览数量，不影响统计结果')
        self.npaths.setFixedWidth(96)
        self.npaths.setCurrentIndex(2)
        self.npaths.currentIndexChanged.connect(self.draw_scene)
        r.addWidget(label('光线'))
        r.addWidget(self.npaths)
        r.addStretch()
        self.view_info = label('左键旋转    右键缩放', 12)
        r.addWidget(self.view_info)
        self.heat, r = page('照度分布', 'map')
        self.map_mode = Combo({False:'线性色标', True:'对数色标'})
        self.map_mode.setFixedWidth(102)
        self.map_mode.currentIndexChanged.connect(self.draw_heat)
        r.addWidget(self.map_mode)
        self.map_description = label('', 12, INK)
        r.addWidget(self.map_description)
        r.addStretch()
        self.hover = label('移动指针查看像素照度', 12)
        r.addWidget(self.hover)
        self.heat.mpl_connect('motion_notify_event', self.probe)
        self.heat.mpl_connect('figure_leave_event', self.probe)
        self.profile, r = page('中心截面', 'plot')
        self.smooth = Combo({False:'中心线', True:'邻线平均'})
        self.smooth.setFixedWidth(102)
        self.smooth.setToolTip('偶数分辨率取中心两条线均值，邻线平均再向两侧各扩 2 条。')
        self.smooth.currentIndexChanged.connect(self.draw_profile)
        r.addWidget(self.smooth)
        r.addSpacing(10)
        r.addWidget(label('━━  X 方向', 12, CYAN, 600))
        r.addWidget(label('━━  Y 方向', 12, GOLD, 600))
        r.addStretch()
        self.section_info = label('移动指针查看两条截面的照度', 12)
        r.addWidget(self.section_info)
        self.profile.mpl_connect('motion_notify_event', self.probe_profile)
        self.profile.mpl_connect('figure_leave_event', self.probe_profile)
        for idx in (1, 2):
            self.tabs.setTabEnabled(idx, False)
        self.tabs.currentChanged.connect(self.switch_page)

        # Results are shared across tabs so comparison does not require switching views.
        box, v = panel('summary', (0, 0, 0, 0), 0)
        summary, stat = panel('box', (14, 6, 14, 6), 12, True)
        for key, title, unit in [('eff', '接收效率', '%'), ('captured', '接收光通量', 'lm'),
                                  ('mean', '平均照度', 'lx'), ('max', '峰值照度', 'lx')]:
            if self.cards:
                stat.addWidget(divider(True))
            col = W.QVBoxLayout()
            col.setSpacing(1)
            col.addWidget(label(title, 12))
            line = row(6)
            value = label('—', 19, CYAN if key == 'eff' else INK, 600, 'Segoe UI')
            line.addWidget(value)
            line.addWidget(label(unit, 13, GREY, family='Segoe UI'))
            line.addStretch()
            col.addLayout(line)
            self.cards[key] = value
            stat.addLayout(col, 1)
        v.addWidget(summary)
        v.addWidget(divider())
        ledger, r = panel('box', (14, 5, 14, 6), 14, True)
        self.balance = label('光通量分配', 12, INK, 600)
        r.addWidget(self.balance)
        for key, title, color in [('captured', '接收', CYAN), ('escaped', '逸出', '#50809b'),
                                  ('absorbed', '吸收', GOLD), ('truncated', '截断', '#8855ad')]:
            col = W.QVBoxLayout()
            col.setSpacing(4)
            numbers = row(4)
            numbers.addWidget(label(title, 12, INK))
            numbers.addStretch()
            lumens = label('—', 12, GREY, family='Segoe UI')
            percent = label('—', 12, color, 600, 'Segoe UI')
            numbers.addWidget(lumens)
            numbers.addWidget(percent)
            bar = W.QProgressBar()
            bar.setRange(0, 10000)
            bar.setTextVisible(False)
            bar.setFixedHeight(4)
            bar.setStyleSheet(f'QProgressBar::chunk {{background:{color};}}')
            bar.setValue(0)
            col.addLayout(numbers)
            col.addWidget(bar)
            self.losses[key] = bar, lumens, percent
            r.addLayout(col, 1)
        v.addWidget(ledger)
        body.addWidget(box)
        return body

    def switch_page(self, index):
        if index == 0:
            self.draw_scene()
        elif index == 1:
            self.draw_heat()
        else:
            self.draw_profile()

    def footer(self):
        foot, r = panel('foot', (16, 0, 16, 0), 12, True)
        foot.setFixedHeight(27)
        r.addWidget(pict('chip', 16))
        self.device = label('等待运行', 12, CYAN)
        r.addWidget(self.device)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedSize(120, 5)
        self.progress.hide()
        r.addWidget(self.progress)
        r.addStretch()
        self.status = label('', 12)
        r.addWidget(self.status)
        return foot

    def stl(self):
        name, _ = W.QFileDialog.getOpenFileName(self, '导入镜面网格（毫米）', str(Path.cwd()), 'STL 网格 (*.stl)')
        if name:
            self.fields['stl_path'].setText(name)

    def snapshot(self):
        return {k: obj.currentData() if isinstance(obj, Combo) else
                obj.text() if isinstance(obj, W.QLineEdit) else obj.value()
                for k, obj in self.fields.items()}

    def commit(self):
        for obj in self.fields.values():
            if isinstance(obj, W.QAbstractSpinBox):
                obj.interpretText()
        self.changed()

    def assign(self, cfg, path=None):
        clean = validate(cfg)
        if MACOS and clean['backend'] not in ENGINES:
            clean['backend'] = 'cpu'
        for key, obj in self.fields.items():
            if isinstance(obj, W.QAbstractSpinBox):
                n = clean[key]
                if not obj.minimum() <= n <= obj.maximum() or round(n, 9) != n:
                    raise ValueError(f'{key} 超出界面输入范围或精度（最多 9 位小数）。')
        self.loading = True
        for k, obj in self.fields.items():
            if isinstance(obj, Combo):
                obj.setCurrentIndex(obj.findData(clean[k]))
            elif isinstance(obj, W.QLineEdit):
                obj.setText(clean[k])
            else:
                obj.setValue(clean[k])
        self.project_path = path
        self.saved = self.snapshot()
        self.loading = False
        self.changed()

    def editing(self):
        if not self.loading:
            self.enable_export(False)
            self.mark('正在编辑参数', GOLD)

    def changed(self):
        if self.loading:
            return
        cfg = self.snapshot()
        mode = cfg['mode']
        show = {'free': (), 'reflector': ('z0', 'r0', 'length', 'r1', 'reflectivity'),
                'stl': ('stl_path', 'reflectivity'),
                'glass': ('z0', 'r0', 'length', 'ior', 'absorption')}[mode]
        for name in ('stl_path', 'z0', 'length', 'r0', 'r1', 'reflectivity', 'ior', 'absorption'):
            self.lines[name].setVisible(name in show)
        self.radius_title.setText('圆柱半径' if mode == 'glass' else '入口半径')
        self.dirty = cfg != self.saved
        title = self.project_path.name if self.project_path else '未命名方案'
        self.setWindowTitle(f'{"* " if self.dirty else ""}{title}   —   基础算例   |   光迹 RayLab')
        if getattr(self, 'last_preview', None) != cfg:
            self.last_preview = cfg
            self.preview_timer.start(130)
        fresh = self.cfg == cfg and self.result is not None
        self.enable_export(fresh and self.worker is None)
        if self.worker is not None:
            return
        if fresh and self.result.get('warning'):
            self.mark('仿真提示  ·  悬停查看', GOLD)
            self.badge.setToolTip(str(self.result['warning']))
        elif fresh:
            self.mark('结果已更新', CYAN)
        elif self.result is not None:
            self.mark('参数已改，统计与照度图为上次结果', GOLD)
        else:
            self.mark('准备就绪', GREY)

    def mark(self, text, color):
        self.badge.setText(text)
        self.badge.setToolTip('')
        self.badge.setStyleSheet(f'color:{color};font-size:12px')

    def confirm_discard(self):
        self.commit()
        if not self.dirty:
            return True
        answer = W.QMessageBox.question(self, '保存方案', '当前参数有改动。是否保存后再继续？',
                                        W.QMessageBox.Save | W.QMessageBox.Discard | W.QMessageBox.Cancel,
                                        W.QMessageBox.Save)
        if answer == W.QMessageBox.Save:
            return bool(self.save_project())
        return answer == W.QMessageBox.Discard

    def new_project(self):
        if self.confirm_discard():
            self.assign(DEFAULTS)
            self.start()

    def open_project(self):
        if not self.confirm_discard():
            return
        filename, _ = W.QFileDialog.getOpenFileName(self, '打开光学方案', str(Path.cwd()), '光学方案 (*.json)')
        if not filename:
            return
        try:
            path = Path(filename)
            project = validate(json.loads(path.read_text(encoding='utf-8-sig')))
            if project['stl_path']:
                project['stl_path'] = str((path.parent/project['stl_path']).resolve())
            self.assign(project, path)
            # Loading a file may select a very large job. Wait for explicit F5.
            if self.project_path:
                self.mark('方案已打开  ·  请运行仿真' if self.cfg is None else '已打开方案  ·  图表为上次结果', GOLD)
                self.enable_export(False)
        except Exception as exc:
            self.error('无法打开方案', str(exc))

    def save_project(self):
        try:
            self.commit()
            cfg = validate(self.snapshot())
            source = self.project_path or Path.cwd()/'光学方案.json'
            filename, _ = W.QFileDialog.getSaveFileName(self, '保存方案参数', str(source), '光学方案 (*.json)')
            if not filename:
                return False
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix('.json')
            if cfg['stl_path']:
                cfg['stl_path'] = str(Path(cfg['stl_path']).resolve())
            f = C.QSaveFile(str(path))
            data = json.dumps(cfg, indent=2, ensure_ascii=False).encode('utf-8')
            if not f.open(C.QIODevice.WriteOnly) or f.write(data) != len(data) or not f.commit():
                raise OSError(f.errorString())
            self.project_path = path
            self.saved = self.snapshot()
            self.changed()
            return True
        except Exception as exc:
            self.error('无法保存方案', str(exc))
            return False

    def export_result(self, ext):
        self.commit()
        if not self.result or self.cfg != self.snapshot() or self.worker:
            return
        name = '光通量统计' if ext == 'json' else '照度分布'
        filename, _ = W.QFileDialog.getSaveFileName(
            self, '导出'+name, str(Path.cwd()/f'{name}.{ext}'), f'{ext.upper()} (*.{ext})')
        if not filename:
            return
        try:
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix('.'+ext)
            grid = self.result['grid']
            if ext == 'csv':
                xy = coord(self.cfg)
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    stream.write('Y_mm / X_mm [lx],'+','.join(f'{x:.12g}' for x in xy)+'\n')
                    np.savetxt(stream, np.column_stack((xy, grid)), delimiter=',', fmt='%.12g')
            elif ext == 'png':
                f = Figure(figsize=(8, 7), facecolor=BG, dpi=200)
                draw_map(f, self.cfg, grid, self.map_mode.currentData(), export=True)
                f.savefig(path, format='png', dpi=220, metadata={'Description': json.dumps(self.cfg)})
            else:
                data = dict(scene=self.cfg, backend=self.result['backend'], seconds=float(self.result['seconds']),
                            warning=self.result.get('warning', ''),
                            flux_lm={k: float(self.result[k]) for k in self.losses},
                            mean_lx=float(grid.mean()), max_lx=float(grid.max()))
                path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
            self.mark('已导出 '+ext.upper(), CYAN)
        except Exception as exc:
            self.error('导出失败', str(exc))

    def start(self):
        self.autorun_timer.stop()
        if self.worker is not None:
            self.stop()
            return
        self.commit()
        try:
            cfg = validate(self.snapshot())
        except Exception as exc:
            self.error('请检查仿真参数', str(exc))
            return
        self.worker = Worker(cfg)
        self.worker.finished.connect(self.finish)
        self.failed = False
        self.pending = cfg
        self.sidebar.setEnabled(False)
        for obj in self.project_actions:
            obj.setEnabled(False)
        self.stop_action.setEnabled(True)
        self.run_button.setText(' 停止仿真   Esc')
        self.run_button.setIcon(icon('stop', '#ffffff'))
        self.mark('仿真中  ·  图表为上次结果' if self.result else '正在计算光路…', GOLD)
        self.enable_export(False)
        self.progress.show()
        self.device.setText(ENGINES[cfg['backend']])
        self.status.setText(f"{MODES[cfg['mode']]}   /   {cfg['rays']:,} 条光线")
        self.worker.start()

    def stop(self):
        if self.worker is None:
            return
        self.worker.cancelled.set()
        self.stop_action.setEnabled(False)
        self.run_button.setEnabled(False)
        self.run_button.setText(' 正在停止…')
        self.mark('正在停止仿真，完成后关闭窗口…' if self.close_pending else '正在停止仿真…', GOLD)

    def accept_result(self, result):
        self.cfg = self.pending
        self.result = result
        try:
            grid = np.asarray(result['grid'])
            flux = self.cfg['flux']
            values = dict(eff=100*result['captured']/flux, captured=result['captured'],
                          mean=grid.mean(), max=grid.max())
            for key, val in values.items():
                self.cards[key].setText(f'{val:,.2f}' if .01 <= val < 1e6 or val == 0 else f'{val:.3e}')
            for k, (bar, lumens, percent) in self.losses.items():
                x = result[k]
                pct = 100*x/flux
                bar.setValue(int(np.clip(round(pct*100), 0, 10000)))
                lumens.setText((f'{x:,.3f}' if .001 <= x < 10000 or x == 0 else f'{x:.2g}')+' lm')
                percent.setText(f'{pct:.2f}%')
            self.balance.setText(f'发射  {flux:,.6g} lm')
            self.tabs.setTabEnabled(1, True)
            self.tabs.setTabEnabled(2, True)
            self.switch_page(self.tabs.currentIndex())
            self.device.setText(str(result['backend']))
            self.device.setToolTip(str(result['backend']))
            p = self.cfg['pixels']
            self.status.setText(f"{MODES[self.cfg['mode']]}      /      {self.cfg['rays']:,} 条光线      /      "
                                f"{p} × {p} px      /      {1000*float(result['seconds']):,.2f} ms")
        except Exception as exc:
            self.sim_error(str(exc), traceback.format_exc())

    def draw_scene(self, *_):
        if self.loading:
            return
        self.preview_timer.stop()
        cfg = self.snapshot()
        current = self.result is not None and cfg == self.cfg
        if current:
            result = self.result
        else:
            try:
                if cfg['mode'] == 'stl':
                    if not (self.cfg and self.cfg['mode'] == 'stl' and cfg['stl_path'] == self.cfg['stl_path']):
                        raise ValueError('请在左侧选择 STL，运行仿真后载入模型')
                    mesh = self.result['mesh']
                else:
                    mesh = build_mesh(cfg)
            except ValueError as exc:
                self.view.figure.clear()
                self.view.figure.set_facecolor(VIEW_BG)
                self.view_ax = None
                self.view_info.setText('模型参数待确认')
                self.view_info.setToolTip(str(exc))
                self.view.draw_idle()
                return
            result = dict(mesh=mesh, paths=[])
        n = self.npaths.currentData() if current else 0
        angles = None if self.view_ax is None else (self.view_ax.elev, self.view_ax.azim)
        self.view_ax = draw_paths(self.view.figure, cfg, result, n)
        if angles:
            self.view_ax.view_init(*angles)
        else:
            self.set_orientation()
        note = f"显示 {min(n, len(result['paths']))} 条" if current else '几何预览'
        self.view_info.setText(note + '     左键旋转    右键缩放')
        self.view_info.setToolTip('')
        self.view.draw_idle()

    def set_orientation(self, *_):
        if self.view_ax is not None:
            angles = {'iso': (26, -56), 'front': (0, -90), 'top': (90, -90), 'side': (0, 0)}
            self.view_ax.view_init(*angles[self.orientation.currentData()])
            self.view.draw_idle()

    def reset(self):
        self.tabs.setCurrentIndex(0)
        self.orientation.setCurrentIndex(0)
        self.view_ax = None
        self.draw_scene()

    def draw_heat(self, *_):
        if self.result:
            self.map_ax = draw_map(self.heat.figure, self.cfg, self.result['grid'], self.map_mode.currentData())
            self.map_description.setText(f"{self.cfg['pixels']} × {self.cfg['pixels']} px    Z = {self.cfg['height']:g} mm")
            self.heat.draw_idle()

    def draw_profile(self, *_):
        if self.result:
            self.section_ax = draw_profile(self.profile.figure, self.cfg, self.result['grid'], self.smooth.currentData())
            self.profile.draw_idle()

    def probe_profile(self, event):
        if not self.result or self.section_ax is None or event.inaxes != self.section_ax or event.xdata is None or event.name == 'figure_leave_event':
            self.section_info.setText('移动指针查看两条截面的照度')
            return
        lx, ly = self.section_ax.lines[:2]
        xy = lx.get_xdata()
        i = np.argmin(np.abs(xy - event.xdata))
        self.section_info.setText(f"{xy[i]:.2f} mm     X {lx.get_ydata()[i]:,.2f} lx     Y {ly.get_ydata()[i]:,.2f} lx")

    def probe(self, event):
        if not self.result or self.map_ax is None or event.inaxes != self.map_ax or event.xdata is None or event.name == 'figure_leave_event':
            self.hover.setText('移动指针查看像素照度')
            return
        width, pixels = self.cfg['width'], self.cfg['pixels']
        ix, iy = [max(0, min(pixels-1, int((z/width + .5)*pixels))) for z in (event.xdata, event.ydata)]
        x, y = [((i+.5)/pixels-.5)*width for i in (ix, iy)]
        self.hover.setText(f"X {x:.2f} mm    Y {y:.2f} mm    ·    {self.result['grid'][iy, ix]:,.2f} lx")

    def sim_error(self, message, details):
        self.failed = True
        self.error_text = (message, details)

    def finish(self):
        job = self.worker
        stopped = job.cancelled.is_set()
        if not stopped:
            if job.problem:
                self.sim_error(*job.problem)
            else:
                self.accept_result(job.result)
        job.deleteLater()
        self.worker = None
        self.sidebar.setEnabled(True)
        self.progress.hide()
        self.stop_action.setEnabled(False)
        self.run_button.setText(f' 运行仿真   {RUN_HINT}')
        self.run_button.setIcon(icon('run', '#ffffff'))
        for obj in [self.run_button] + self.project_actions:
            obj.setEnabled(True)
        self.changed()
        if stopped:
            self.device.setText('已停止')
            self.status.clear()
            self.mark('已停止  ·  保留上次结果' if self.result else '已停止仿真', GOLD)
        elif self.failed:
            self.device.setText('运行失败')
            self.status.clear()
            self.mark('仿真失败  ·  图表为上次结果' if self.result else '仿真失败', GOLD)
            self.enable_export(False)
            self.error('仿真失败', *self.error_text)
        elif not self.result.get('warning'):
            self.badge.setToolTip('')
        if self.close_pending:
            self.close_pending = False
            self.close()

    def error(self, title, message, details=''):
        box = W.QMessageBox(W.QMessageBox.Warning, title, '', W.QMessageBox.Ok, self)
        box.setTextFormat(Qt.PlainText)
        box.setText(message)
        if details:
            box.setDetailedText(details)
        box.exec_()

    def closeEvent(self, event):
        self.autorun_timer.stop()
        if self.worker is not None:
            self.close_pending = True
            self.stop()
            event.ignore()
        elif not self.confirm_discard():
            event.ignore()
        else:
            event.accept()


def main():
    C.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    C.QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = W.QApplication(sys.argv)
    app.setApplicationName('RayLab')
    app.setApplicationVersion(APP_VERSION)
    app.setStyle('Fusion')
    window = MainWindow()
    available = app.primaryScreen().availableGeometry()
    window.resize(min(1440, available.width()-20), min(900, available.height()-65))
    window.show()
    window.updates.start_automatic()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
