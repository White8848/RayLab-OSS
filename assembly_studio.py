"""光迹 RayLab · RGB 发光组件工程仿真。"""

from copy import deepcopy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import traceback

import numpy as np
from matplotlib.figure import Figure
from desktop_ui import MACOS, REDO_KEY, RUN_HINT, bind_key, menu_title, shortcut_hint
from ui_kit import (
    C,
    G,
    W,
    Qt,
    BLUE,
    GREEN,
    GREY,
    INK,
    GOLD,
    Canvas,
    Combo,
    Decimal,
    Integer,
    STYLE,
    Group,
    icon,
    label,
    pict,
    row,
    panel,
    divider,
    tool,
    make_button,
    choice,
    note,
    small_label,
    bar,
    split,
)
import adaptive_trace as adaptive
from portable_trace import TraceCancelled, check_cancelled
from app_paths import APP_VERSION, DIALOG_DIR, WORK_DIR
from update_dialog import UpdateDialog
from project_bundle import bundle_document, check_mesh, copy_inputs, project_files, read_bundle, write_bundle
from project_dialog import NewProjectDialog, StartPage, project_prompt
from project_draft import attach_model, blank_project, is_draft, validate_draft
from camera_model import camera, measurement_name
from transport_config import incident_faces, move_screen_outside, screen_clearance
from light_sources import summary as source_summary
from preview_widgets import Spark, MiniMap
from compare_panel import ComparePanel
from studio_plot import BG
from assembly_plot import Viewport, warm_view, draw_map, draw_profile, profile_data, field, coord, axes_of, incident_index


KINDS = {'glass': '透光介质', 'opaque': '不透明', 'ignore': '忽略'}
MAPS = {
    'luminance': '正面亮度',
    'L-R': 'R 红光亮度',
    'L-G': 'G 绿光亮度',
    'L-B': 'B 蓝光亮度',
    'total': '出射屏照度',
    'incident': '界面入射照度',
    'R': 'R 红光照度',
    'G': 'G 绿光照度',
    'B': 'B 蓝光照度',
}
MATERIAL_KEYS = ('kind', 'rho', 'specular', 'ior', 'mu_a', 'mu_s', 'g', 'loading')
AXES = {key: key for key in ('+Y', '-Y', '+X', '-X', '+Z', '-Z')}
DROP_TASKS = {'.step': 'import', '.stp': 'import', '.npz': 'import', '.json': 'open', '.raylab': 'open'}
JSON_FILTER = '光学工程 JSON (*.json)'


def incident_mode(index):
    return f'incident:{index}' if index else 'incident'


def uniformity_text(stats):
    if not stats:
        return '—'
    if stats.get('uniformity_valid') is False or stats.get('p90') == 0:
        return '— (P90=0)'
    return f"{stats['uniformity']:.2%}"


def read_project(filename, cfg=None):
    # Resolve light file references even for an incomplete project being repaired.
    # Full validation runs in Job before the document can enter the workbench.
    from raylab_ai.project import read, ref, schema
    path = Path(filename)
    if cfg is None:
        cfg = read(path)
    if not isinstance(cfg.get('cache'), str):
        raise ValueError('请选择装配工程。基础算例请从“基础算例”窗口打开。')
    for node, key in project_files(cfg):
        node[key] = str(ref(path.parent, node[key]))
    if not is_draft(cfg) and not Path(cfg['cache']).is_file():
        raise ValueError('找不到工程依赖的 NPZ 网格。请恢复网格文件，或重新导入 STEP。')
    for key in schema.hardware:
        cfg.pop(key, None)
    return cfg


class Job(C.QThread):
    """File conversion, runtime compilation and tracing run away from the UI thread."""

    stage = C.pyqtSignal(str)
    batch_done = C.pyqtSignal(object)
    ray_progress = C.pyqtSignal(object, object)

    def __init__(self, task, cfg=None, path=None, seeds=None):
        super().__init__()
        self.seeds = seeds
        self.task = task
        self.path = path
        self.cfg = deepcopy(cfg)
        self.problem = self.result = self.parts = None
        self.draft = None
        self.bundle_dir = None
        self.hardware = {}
        self.stopped_empty = False
        self.stop_requested = Event()
        self._next_update = 0.

    def report_progress(self, done, total):
        # CPU workers serialize reports. Keep the GUI queue short even on a fast device.
        now = monotonic()
        if now >= self._next_update or done == total:
            self._next_update = now + .1
            self.ray_progress.emit(done, total)

    def run(self):
        try:
            from assembly import import_project, simulate, get_parts, validate

            if self.task == 'new':
                self.name = self.cfg['name']
                self.template = self.cfg['template']
                if self.template == 'blank':
                    self.cfg = blank_project()
                else:
                    from project_templates import create_project
                    self.stage.emit('正在创建模板模型…')
                    self.cfg = create_project(self.template)
            elif self.task == 'import':
                self.stage.emit('正在解析装配体并划分网格…')
                self.cfg = import_project(str(self.path), **(self.cfg or {}))
                if self.draft is not None:
                    self.cfg = attach_model(self.draft, self.cfg)
            elif self.task == 'open':
                from raylab_ai import project as api
                self.file_stamp = Path(self.path).stat().st_mtime_ns
                if Path(self.path).suffix.lower() == '.raylab':
                    self.stage.emit('正在读取 RayLab 工程包…')
                    self.bundle_dir = TemporaryDirectory(prefix='raylab-', ignore_cleanup_errors=True)
                    doc = read_bundle(self.path, Path(self.bundle_dir.name).resolve())
                else:
                    doc = api.read(self.path)
                if 'extends' in doc:
                    import uuid
                    self.stage.emit('正在构建 AI 配方并检查实体与评价区…')
                    output = WORK_DIR / 'recipes' / uuid.uuid4().hex
                    api.compile_project(*api.source(self.path), {}, output)
                    self.recipe_path = self.path
                    self.path = output / 'project.json'
                    doc = api.read(self.path)
                # Keep CLI backend choices on disk without changing local device settings.
                self.hardware = {k: doc[k] for k in api.schema.hardware if k in doc}
                self.cfg = read_project(self.path, doc)
                if not is_draft(self.cfg):
                    api.schema.validate(self.cfg, 'project')
            elif self.cfg is None:
                raise ValueError('请先新建或打开工程。')
            if self.task in ('new', 'open') and is_draft(self.cfg):
                validate_draft(self.cfg)
                self.parts = []
                return
            if not self.cfg.get('materials'):
                raise ValueError('工程中未找到实体材料。')
            for m in self.cfg['materials']:
                m.setdefault('loading', 3.0)
            self.cfg.setdefault('cutoff', 1.0e-8)
            self.cfg.setdefault('exponent', 1.0)
            self.cfg.setdefault('roi_mode', 'circle')
            if self.task in ('new', 'open', 'import'):
                self.parts = get_parts(self.cfg)
                if self.task != 'import':
                    validate(self.cfg, self.parts)
                    adaptive.settings(self.cfg)
                    for m, part in zip(self.cfg['materials'], self.parts):
                        if m['name'] != part['name']:
                            raise ValueError(
                                '材料表与网格的零件名称或顺序不一致。请核对工程引用的 NPZ 文件。'
                            )
            else:
                from compute_device import plan, options
                cancelled = self.stop_requested.is_set
                check_cancelled(cancelled)
                run_cfg = self.cfg
                if MACOS:
                    # A portable project can carry a strict backend from the CLI.
                    # Use this Mac's selection without rewriting the original project.
                    run_cfg = self.cfg.copy()
                    for key in ('backend', 'strict_backend', 'cpu_threads', 'gpu_device'):
                        run_cfg.pop(key, None)
                opts = options(run_cfg)
                queue, _ = plan(opts)
                check_cancelled(cancelled)
                if queue and queue[0][0]=='cpu':
                    self.stage.emit(f"正在使用 CPU 追迹，最多 {opts['threads']} 线程…")
                elif queue and queue[0][0] == 'metal':
                    self.stage.emit('正在使用 Metal GPU 追迹…')
                else:
                    self.stage.emit('正在追迹光线并统计接收面…')
                if self.seeds or run_cfg.get('auto_mode') == 'adaptive':
                    self.result = adaptive.solve(run_cfg, cancelled=cancelled,
                                                 on_row=self.batch_done.emit, seeds=self.seeds)
                else:
                    self.result = simulate(run_cfg, cancelled=cancelled, progress=self.report_progress)
                if self.result is None:
                    self.stopped_empty = True
                    return
                self.parts = self.result['parts']
            if not self.parts or len(self.parts) != len(self.cfg['materials']):
                raise ValueError('工程材料数量与网格实体数不一致。')
            self.stage.emit('正在准备三维视图…')
            warm_view()
        except TraceCancelled:
            self.stopped_empty = True
        except Exception as exc:
            if self.bundle_dir:
                self.bundle_dir.cleanup()
            self.problem = (str(exc), traceback.format_exc())


class MainWindow(W.QMainWindow):
    def __init__(self):
        super().__init__()
        if os.name == 'nt' and not G.QFontDatabase().families():
            fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
            for name in ('msyh.ttc', 'msyhbd.ttc', 'segoeui.ttf', 'seguisb.ttf'):
                G.QFontDatabase.addApplicationFont(str(fonts / name))
        self.setStyleSheet(STYLE)
        self.setWindowIcon(icon('logo'))
        self.setWindowTitle('RayLab   ·   非序列光学仿真   |   多介质与接收器')
        self.resize(1560, 960)
        self.setMinimumSize(1030, 630)
        self.loading = True
        self.worker = self.project = self.saved = self.cfg = self.result = self.project_path = None
        self._close_after_stop = False
        self.basic = self.map_ax = self.error_text = None
        self._heat_key = self._profile_key = None
        self.failed = False
        self.selection = 0
        self.parts = []
        self.fields, self.controls, self.cards, self.losses = {}, {}, {}, {}
        self.channel_checks, self.actions, self.part_items = [], [], []
        self.previous_mcd = [1.0] * 3
        self.idle_actions = []
        self.document_actions = []
        self.file_hardware = {}
        self.file_stamp = None
        self.recipe_path = None
        self.bundle_dir = None
        self.last_directory = DIALOG_DIR
        self.template = None
        self.undo_stack, self.redo_stack = [], []
        self.snapshot = self.fixed_layout = None
        self.last_clip, self.last_rays = 2, 48
        self.layout_file = WORK_DIR / "workspace-layout.json"
        self.current_name = '装配工程'
        self.compare_dirty = True
        self.edit_pending = False
        self.picking_optimization = False
        root, body = panel()
        self.setCentralWidget(root)
        body.addWidget(self._header())
        body.addWidget(self._ribbon())
        body.addWidget(self._engineering())
        self.horizontal = split(Qt.Horizontal)
        self.left = self._explorer()
        self.middle = self._workspace()
        self.right = self._inspector()
        for w in (self.left, self.middle, self.right):
            self.horizontal.addWidget(w)
        body.addWidget(self.horizontal, 1)
        body.addWidget(self._footer())
        self._menus()
        self.setAcceptDrops(True)
        self._setup_drop_hint()
        self.reset_layout()
        self.loading = False
        self.busy(False)
        self.cut.setCurrentIndex(self.cut.findData(-1))
        self.status.setText(shortcut_hint('Ctrl+N 新建工程    /    Ctrl+O 打开    /    Ctrl+I 导入模型'))

    def _setup_drop_hint(self):
        box, layout = panel('dropHint', space=8)
        box.setParent(self.centralWidget())
        box.setAttribute(Qt.WA_TransparentForMouseEvents)
        box.setStyleSheet('QFrame#dropHint {background:rgba(15, 39, 65, 225);'
                          'border:2px dashed #82c5ff; border-radius:10px;}')
        layout.addStretch()
        layout.addWidget(pict('import', 38, '#99d5ff'), 0, Qt.AlignCenter)
        self.drop_title = label('', 19, 'white', 600)
        self.drop_name = label('', 14, '#cae5ff')
        layout.addWidget(self.drop_title, 0, Qt.AlignCenter)
        layout.addWidget(self.drop_name, 0, Qt.AlignCenter)
        layout.addStretch()
        self.drop_hint = box
        box.hide()

    def _drop_file(self, event):
        if self.worker is not None or not event.possibleActions() & Qt.CopyAction:
            return None
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        task = DROP_TASKS.get(path.suffix.lower())
        if task and path.is_absolute() and path.is_file():
            return task, path
        return None

    def dragEnterEvent(self, event):
        target = self._drop_file(event)
        if not target:
            event.ignore()
            return
        task, path = target
        title = '松开以导入模型' if task == 'import' else '松开以打开工程或配方'
        if task == 'import' and is_draft(self.project):
            title = '松开以将模型添加到当前工程'
        elif self.project:
            title += '，替换当前工程'
        self.drop_title.setText(title)
        self.drop_hint.setGeometry(self.centralWidget().rect().adjusted(10, 10, -10, -10))
        self.drop_name.setText(self.drop_name.fontMetrics().elidedText(
            path.name, Qt.ElideMiddle, self.drop_hint.width() - 64))
        self.drop_hint.raise_()
        self.drop_hint.show()
        event.setDropAction(Qt.CopyAction)
        event.accept()

    def dragMoveEvent(self, event):
        if self.worker is not None or self.drop_hint.isHidden() or not event.possibleActions() & Qt.CopyAction:
            event.ignore()
            return
        event.setDropAction(Qt.CopyAction)
        event.accept()

    def dragLeaveEvent(self, event):
        self.drop_hint.hide()
        event.accept()

    def dropEvent(self, event):
        self.drop_hint.hide()
        target = self._drop_file(event)
        if not target or not self.prepare_switch(target[0]):
            event.ignore()
            return
        task, path = target
        # Finder and Explorer must leave the original file in place.
        event.setDropAction(Qt.CopyAction)
        event.accept()
        self.launch(task, path=str(path))

    def _header(self):
        header, r = panel('brand', (14, 0, 12, 0), 7, True)
        header.setFixedHeight(37)
        r.addWidget(pict('logo', 26))
        r.addWidget(label('RayLab', 20, 'white', 600, 'Segoe UI'))
        self.updates = UpdateDialog(self)
        self.version_button = self.updates.version_button(self, dark=True)
        r.addWidget(self.version_button)
        r.addSpacing(4)
        self.menus = self.menuBar() if MACOS else W.QMenuBar()
        self.menus.setNativeMenuBar(MACOS)
        if not MACOS:
            r.addWidget(self.menus)
        r.addStretch()
        r.addWidget(pict('file', 15, '#c2d5ec'))
        self.doc = label('未打开工程', 12, '#e3eefc')
        self.doc.setMaximumWidth(240)
        r.addWidget(self.doc)
        self.file_notice = label('', 12, '#97ccff')
        self.file_notice.hide()
        self.notice_timer = C.QTimer(self)
        self.notice_timer.setSingleShot(True)
        self.notice_timer.timeout.connect(self.file_notice.hide)
        r.addWidget(self.file_notice)
        r.addSpacing(10)
        self.badge = label('准备就绪', 12, '#bbd7fa')
        r.addWidget(self.badge)
        return header

    def _ribbon(self):
        box, r = panel('tools', (9, 3, 14, 4), 1, True)
        box.setFixedHeight(64)
        self.ribbon = []

        def action(name, code, fn, tip='', guard=True):
            btn = tool(code, tip or name, fn, name, True)
            btn.setProperty('fullText', name)
            r.addWidget(btn)
            self.ribbon.append(btn)
            if guard == 'document':
                self.document_actions.append(btn)
            elif guard:
                self.actions.append(btn)
            return btn

        def group():
            r.addSpacing(5)
            r.addWidget(divider(True, 39))
            r.addSpacing(5)

        self.new_button = action('新建', 'new', self.new_project, '新建工程   Ctrl+N', False)
        self.open_button = action('打开', 'open', self.open_project, '打开工程   Ctrl+O', False)
        self.save_button = action('保存', 'save', self.save_project, '保存工程与参数   Ctrl+S', 'document')
        self.import_button = action('导入模型', 'import', self.import_cad, '导入 STEP 或网格   Ctrl+I', False)
        self.idle_actions.extend([self.new_button, self.open_button, self.import_button])
        group()
        self.tabs = W.QButtonGroup(self)
        for i, (name, code) in enumerate(
            [('零件材料', 'material'), ('RGB 光源', 'light'), ('接收器', 'target'), ('追迹设置', 'chip')]
        ):
            b = action(name, code, lambda _, k=i: self.show_properties(k), guard='document' if i else True)
            self.tabs.addButton(b, i)
        group()
        action('轴测图', 'cube', lambda: self.orient('iso'), '重置三维视角   0')
        action('适配窗口', 'fit', lambda: self.orient('fit'), '居中并适配   F')
        self.slice_btn = action('剖切', 'cut', self.toggle_section, '显示或隐藏剖切面')
        self.ray_btn = action('光路', 'ray', self.toggle_paths, '显示或隐藏抽样光线', False)
        for b in (self.slice_btn, self.ray_btn):
            b.setCheckable(True)
            b.setChecked(True)
        self.tabs.setExclusive(False)
        group()
        action(
            '方案对比', 'compare', lambda: self.pages.setCurrentIndex(3), '打开统一色标对比   Ctrl+4', False
        )
        self.export = action('导出结果', 'export', None, '导出当前分布图、剖面、矩阵或统计', False)
        self.export.setEnabled(False)
        self.export_menu = W.QMenu('导出当前工程结果', self)
        for title, fmt in [
            ('分布图  ·  PNG', 'png'),
            ('接收面矩阵  ·  CSV', 'csv'),
            ('剖面曲线  ·  CSV', 'profile'),
            ('仿真统计与设置  ·  JSON', 'json'),
            ('自动收敛记录  ·  CSV', 'history'),
        ]:
            self.export_menu.addAction(title, lambda _=False, f=fmt: self.export_result(f))
        self.image_action, self.matrix_action, self.profile_action = self.export_menu.actions()[:3]
        self.export_menu.aboutToShow.connect(self._export_labels)
        self.history_export = self.export_menu.actions()[-1]
        self.history_export.setEnabled(False)
        self.surface_export = self.export_menu.addMenu('三维表面照度  ·  CSV')
        self.surface_export.menuAction().setVisible(False)
        self.export.clicked.connect(
            lambda: self.export_menu.popup(self.export.mapToGlobal(C.QPoint(0, self.export.height())))
        )
        r.addStretch()
        self.run_button = make_button(f' 运行仿真   {RUN_HINT}', self.start, 'run', 'run')
        self.run_button.setFixedHeight(38)
        self.run_button.setToolTip(f'运行当前工程   {RUN_HINT}')
        r.addWidget(self.run_button)
        return box

    def _engineering(self):
        box, h = panel('header', (13, 2, 10, 3), 5, True)
        box.setFixedHeight(34)
        h.addWidget(label('工程工具', 12, GREY, 600))
        h.addSpacing(6)
        self.engineering_actions = []
        for i, (title, symbol, callback, tip) in enumerate(
            [
                ('材料库', 'material', self.configure_material, '管理、导入和导出光学材料   Ctrl+M'),
                ('表面属性', 'cube', self.configure_surfaces, '按 CAD 面或区域赋值，Shift + 单击三维实体面'),
                ('样片拟合', 'plot', self.fit_sample, '按平板透射数据反求散射与吸收系数'),
                ('光源阵列', 'light', self.configure_sources, '逐灯配光、光线文件、位置与阵列'),
                ('观察设置', 'target', self.configure_camera, '平行视锥或有限入瞳亮度测量'),
                ('参数扫描', 'grid', lambda: self.study('scan'), '亮度下限约束下的均匀度优化'),
                ('收敛检验', 'check', lambda: self.study('convergence'), '设定采样目标，检查均匀度区间和自动停止条件'),
                ('逐灯核算', 'bars', self.budget, '查看各光源各通道的光通量去向'),
                ('实测对标', 'compare', self.reference, '导入实测或其他仿真的亮度 CSV，在统一坐标下查看误差'),
            ]
        ):
            if i in (0, 3, 5, 7):
                h.addWidget(divider(True, 18))
            b = tool(symbol, tip, lambda _, fn=callback: fn(), title)
            if i == 0:
                self.material_button = b
                self.idle_actions.append(b)
            elif i == 7:
                self.budget_button = b
                b.setEnabled(False)
            elif i == 8:
                self.reference_button = b
                b.setEnabled(False)
            elif i in (3, 4):
                self.document_actions.append(b)
            else:
                self.actions.append(b)
            self.engineering_actions.append((title, symbol, callback))
            h.addWidget(b)
        h.addStretch()
        return box

    def _menus(self):
        def menu(name):
            m = self.menus.addMenu(menu_title(name))
            m.setStyleSheet('QMenu {color:#1d3048;background:white;}')
            return m

        def add(m, text, fn, key=None, glyph=None, guard=False):
            a = m.addAction(text)
            if glyph:
                a.setIcon(icon(glyph))
            if key:
                bind_key(a, key)
            a.triggered.connect(lambda _: fn())
            if guard == 'document':
                self.document_actions.append(a)
            elif guard:
                self.actions.append(a)
            return a

        m = menu('文件(&F)')
        self.new_action = add(m, '新建工程…', self.new_project, 'Ctrl+N', 'new')
        self.idle_actions.append(self.new_action)
        self.idle_actions.append(add(m, '打开工程或 AI 配方…', self.open_project, 'Ctrl+O', 'open'))
        self.idle_actions.append(add(m, '导入 STEP / NPZ…', self.import_cad, 'Ctrl+I', 'import'))
        self.idle_actions.append(add(m, '精细导入 STEP…', lambda: self.import_cad(fine=True), None, 'import'))
        m.addSeparator()
        self.save_action = add(m, '保存工程', self.save_project, 'Ctrl+S', 'save', 'document')
        self.save_as_action = add(m, '工程另存为…', self.save_as, 'Ctrl+Shift+S', 'save', 'document')
        add(m, '导出 AI 工程包…', self.export_ai, None, 'save', True)
        m.addSeparator()
        m.addMenu(self.export_menu)
        add(m, '关闭', self.close, 'Ctrl+W' if MACOS else 'Alt+F4')
        m = menu('编辑(&E)')
        self.undo_action = add(m, '撤销参数修改', lambda: self.history(-1), 'Ctrl+Z', 'undo')
        self.redo_action = add(m, '重做参数修改', lambda: self.history(1), REDO_KEY, 'redo')
        m.addSeparator()
        add(m, '单独显示选中零件', lambda: self.visibility(True), 'Ctrl+L', 'solo', True)
        add(m, '显示全部零件', lambda: self.visibility(False), 'Ctrl+Alt+L', 'eye', True)
        m = menu('视图(&V)')
        for i, (name, key) in enumerate(
            [('三维模型', 'Ctrl+1'), ('接收面分布', 'Ctrl+2'), ('分布剖面', 'Ctrl+3'), ('方案对比', 'Ctrl+4')]
        ):
            add(m, name, lambda k=i: self.pages.setCurrentIndex(k), key)
        m.addSeparator()
        for k, (name, code) in enumerate(
            [
                ('轴测图', 'iso'),
                ('正视  +Z', 'front'),
                ('俯视  +Y', 'top'),
                ('右视  +X', 'right'),
                ('适配窗口', 'fit'),
            ]
        ):
            add(m, name, lambda n=code: self.orient(n), str(k) if k < 4 else 'F')
        m.addSeparator()
        for i, name in enumerate(['工程树', '属性编辑器', '输出面板']):
            add(m, '切换' + name, lambda k=i: self.toggle_panel(k), 'F' + str(i + 6))
        add(m, '专注视图', self.focus_view, 'F11', 'focus')
        add(m, '恢复默认布局', self.reset_layout, 'Ctrl+Shift+0')
        m = menu('光学(&O)')
        for i, (text, glyph) in enumerate(
            [('零件材料', 'material'), ('RGB 光源', 'light'), ('接收器', 'target'), ('追迹设置', 'chip')]
        ):
            add(m, text, lambda k=i: self.show_properties(k), None, glyph, 'document' if i else True)
        m.addSeparator()
        for i, (title, symbol, fn) in enumerate(self.engineering_actions[:5]):
            if i == 0:
                self.material_action = add(m, title + '…', fn, 'Ctrl+M', symbol)
                self.idle_actions.append(self.material_action)
            else:
                add(m, title + '…', fn, None, symbol, 'document' if i in (3, 4) else True)
        m = menu('仿真(&S)')
        self.idle_actions.append(add(m, '计算设备…', self.select_compute, 'Ctrl+Shift+D', 'chip'))
        m.addSeparator()
        for title, symbol, fn in self.engineering_actions[5:7]:
            add(m, title + '…', fn, None, symbol, True)
        add(m, '曲面自动优化…', self.start_optimization_pick, None, 'plot', True)
        m.addSeparator()
        add(m, '运行仿真', self.start, 'F5', 'run', True)
        self.stop_action = add(m, '停止仿真', self.stop_simulation, 'Esc', 'stop')
        self.stop_action.setEnabled(False)
        m.addSeparator()
        self.idle_actions.append(add(m, '基础算例…', self.open_basic, None, 'chip'))
        m = menu('光学校核(&L)')
        add(m, '介质、接触与接收器…', self.transport_setup, 'Ctrl+Shift+I', 'cube', True)
        add(m, 'LightTools 对标…', self.lighttools, 'Ctrl+Shift+L', 'compare', True)
        add(m, '三批复核当前工程', self.replicate, 'Ctrl+Shift+F5', 'run', True)
        m = menu('结果(&R)')
        self.audit_action = add(m, '逐灯光通量核算…', self.budget, None, 'bars')
        self.reference_action = add(m, '实测或参考亮度对标…', self.reference, None, 'compare')
        self.pin_action = add(m, '固定本次结果并对比', self.pin_current, 'Ctrl+Shift+P', 'pin')
        add(m, '对比方案', lambda: self.pages.setCurrentIndex(3), None, 'compare')
        for i, name in enumerate(['光通量与剖面', '零件通量明细', '求解日志', '接收器明细']):
            add(m, name, lambda k=i: self.show_output(k))
        m = menu('帮助(&H)')
        add(m, '操作指南与快捷键', self.help_dialog, 'F1')
        add(m, '检查更新…', self.updates.check_now)
        add(m, '关于 RayLab', self.updates.present).setMenuRole(W.QAction.AboutRole)

    def _explorer(self):
        box, v = panel()
        box.setMinimumWidth(206)
        head, r = bar('工程树', 'material')
        r.addWidget(tool('solo', '单独显示所选零件   Ctrl+L', lambda: self.visibility(True)))
        r.addWidget(tool('eye', '显示全部零件   Ctrl+Alt+L', lambda: self.visibility(False)))
        v.addWidget(head)
        search, l = panel('body', (9, 8, 9, 6), 0, True)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText('查找零件或材料')
        self.search.addAction(icon('search', GREY), W.QLineEdit.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_parts)
        l.addWidget(self.search)
        v.addWidget(search)
        tree = self.tree = W.QTreeWidget()
        tree.setColumnCount(2)
        tree.header().hide()
        tree.header().setStretchLastSection(False)
        tree.header().setSectionResizeMode(0, W.QHeaderView.Stretch)
        tree.header().setSectionResizeMode(1, W.QHeaderView.Fixed)
        tree.setColumnWidth(1, 28)
        tree.setIconSize(C.QSize(16, 16))
        tree.setIndentation(16)
        tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tree.setUniformRowHeights(True)
        tree.setContextMenuPolicy(Qt.CustomContextMenu)
        tree.customContextMenuRequested.connect(self.tree_menu)
        tree.currentItemChanged.connect(self.tree_select)
        tree.itemClicked.connect(self.tree_clicked)
        v.addWidget(tree, 1)
        self.mesh_info = small_label('尚未导入装配')
        self.mesh_info.setContentsMargins(12, 4, 2, 8)
        v.addWidget(self.mesh_info)
        head, r = bar('观察亮度与出射效率', 'bars')
        self.metrics_stale = label('上次', 12, GOLD)
        self.metrics_stale.hide()
        r.addWidget(self.metrics_stale)
        self.pin = tool('pin', '固定本次结果并与下次对比   Ctrl+Shift+P', self.pin_current)
        r.addWidget(self.pin)
        v.addWidget(head)
        stats, area = panel('body', (12, 6, 12, 8), 1)
        for key, name, unit, hint in [
            ('uniformity', '亮度  P10/P90', '%', '评价区内分区亮度的第 10 与第 90 百分位数之比。界面照度均匀度见接收器明细。'),
            ('mean', '平均亮度', 'cd/m²', '观察锥内的评价区平均亮度'),
            ('cv', '变异系数  CV', '%', '分区亮度标准差除以均值，越低越均匀'),
            ('efficiency', '主屏接收效率', '%', '主出射屏全角度捕获光通量与发射光通量之比，不累加界面与辅助屏。'),
        ]:
            line, h = panel('body', space=4, horizontal=True)
            line.setFixedHeight(29)
            line.setToolTip(hint)
            h.addWidget(small_label(name), 1)
            self.cards[key] = label('—', 17, BLUE if key == 'uniformity' else INK, 600, 'Segoe UI')
            h.addWidget(self.cards[key])
            h.addWidget(label(unit, 12))
            area.addWidget(line)
        self.interval_note = note('')
        self.interval_note.hide()
        area.addWidget(self.interval_note)
        v.addWidget(stats)
        return box

    def _inspector(self):
        box, v = panel()
        box.setMinimumWidth(272)
        head, r = bar('属性编辑器', 'panel')
        self.undo_btn = tool('undo', '撤销   Ctrl+Z', lambda: self.history(-1))
        self.redo_btn = tool('redo', f'重做   {REDO_KEY}', lambda: self.history(1))
        r.addWidget(self.undo_btn)
        r.addWidget(self.redo_btn)
        v.addWidget(head)
        self.right_split = split(Qt.Vertical)
        self.page_stack = W.QStackedWidget()
        for fn in (self._materials, self._source, self._detector, self._trace):
            page = W.QScrollArea()
            page.setWidgetResizable(True)
            page.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            content, layout = panel()
            fn(layout)
            layout.addStretch()
            page.setWidget(content)
            self.page_stack.addWidget(page)
        self.page_stack.setMinimumHeight(145)
        self.page_stack.currentChanged.connect(self._receiver_page_changed)
        self.right_split.addWidget(self.page_stack)
        preview, r = panel()
        head, h = bar('正面亮度预览', 'map')
        self.preview_stale = label('上次结果', 12, GOLD)
        self.preview_stale.hide()
        h.addWidget(self.preview_stale)
        h.addWidget(label('cd/m²', 12))
        h.addWidget(tool('pop', '打开接收面分布   Ctrl+2', lambda: self.open_preview(1)))
        r.addWidget(head)
        self.preview = MiniMap()
        self.preview.clicked.connect(lambda: self.open_preview(1))
        r.addWidget(self.preview, 1)
        self.right_split.addWidget(preview)
        v.addWidget(self.right_split, 1)
        return box

    def _materials(self, v):
        intro, r = panel('body', (12, 10, 12, 10), 3)
        self.part_name = small_label('未选中零件', 15, INK)
        self.part_name.setStyleSheet('font-weight:bold; font-size:15px;')
        r.addWidget(self.part_name)
        self.cad_name = small_label('')
        r.addWidget(self.cad_name)
        self.dimensions = small_label('')
        r.addWidget(self.dimensions)
        v.addWidget(intro)
        core = Group('光学材料')
        v.addWidget(core)
        core.head.addStretch()
        library = make_button('材料库…', self.configure_material, 'material', 'mini')
        library.setToolTip(shortcut_hint('从材料库选择、导入或导出   Ctrl+M'))
        core.head.addWidget(library)
        self.material_source = small_label('', 12, BLUE)
        self.material_source.hide()
        core.area.addWidget(self.material_source)
        self.spectral_rows, self.clear_spectral_buttons = {}, {}
        self.add_value(core.area, 'kind', '交互类型', kind=KINDS)
        self.add_value(core.area, 'rho', '总反射率', bounds=(0.0, 1.0), step=0.01)
        self.add_value(
            core.area,
            'specular',
            '镜面反射占比',
            bounds=(0.0, 1.0),
            step=0.01,
            hint='占反射光通量的比例，余量按漫反射处理。',
        )
        self.add_value(core.area, 'ior', '折射率', bounds=(1.0, 10.0), step=0.01)
        self.add_value(core.area, 'mu_a', '吸收系数', '1/mm', step=0.001)
        self.diffuser = Group('体散射与扩散粉')
        v.addWidget(self.diffuser)
        a = self.diffuser.area
        self.add_value(
            a,
            'loading',
            '扩散粉添加量',
            '‰',
            bounds=(0.0, 1000.0),
            color=BLUE,
            hint='按 3‰ 参考点线性缩放，未作浓度标定。',
        )
        self.add_value(a, 'mu_s', '3‰ 参考散射系数', '1/mm')
        self.add_value(a, 'g', '各向异性 g', bounds=(-0.999, 0.999), step=0.01)
        self.effective = small_label('', 12, BLUE)
        self.effective.setWordWrap(True)
        a.addWidget(self.effective)
        box, r = panel('body', (12, 4, 12, 8), 9)
        self.mat_note = note('', True)
        r.addWidget(self.mat_note)
        v.addWidget(box)

    def select_compute(self):
        if self.worker is not None:
            return
        from device_dialog import DeviceDialog, caption
        dialog=DeviceDialog(self.result, self)
        if dialog.exec_()==W.QDialog.Accepted:
            self.hardware_button.setText(caption())
            self.append_log('已保存计算设备偏好。下次运行使用新设置，当前结果保留原设备记录。')
        dialog.deleteLater()

    def _trace(self, v):
        from device_dialog import caption
        compute=Group('硬件与后端')
        self.hardware_button=make_button(caption(), self.select_compute, 'chip','sub')
        compute.area.addWidget(self.hardware_button)
        compute.area.addWidget(note('M4 及更新芯片可选 Metal 加速。精度复核建议使用 CPU。'
                                    if MACOS else '未找到兼容显卡或驱动不可用时，自动使用多线程 CPU。'))
        v.addWidget(compute)
        a = Group('蒙特卡洛追迹')
        v.addWidget(a)
        l = a.area
        self.add_value(l, 'auto_mode', '采样方式', kind={'fixed':'固定光线数','adaptive':'自动收敛'})
        self.add_value(l, 'auto_batch', '每批每灯每色', kind=int, bounds=(1, 100_000_000), step=50000)
        self.add_value(l, 'auto_uniformity', 'U 目标半宽', '百分点', bounds=(.0001,100.), step=.1)
        self.add_value(l, 'auto_brightness', '亮度相对半宽', '%', bounds=(.0001,100.), step=.1)
        self.add_value(l, 'auto_min', '最少批次', kind=int, bounds=(6,1000), step=1)
        self.add_value(l, 'auto_max', '最多批次', kind=int, bounds=(6,1000), step=1)
        self.batch_adjustment = note('', True)
        self.batch_adjustment.hide()
        l.addWidget(self.batch_adjustment)
        self.auto_hint = note('按约 95% 区间估计。两项半宽连续两批达标，且分半检查通过时停止。到上限仍未达标会明确提示。')
        l.addWidget(self.auto_hint)
        self.add_value(l, 'rays', '每灯每色光线数', kind=int, bounds=(1, 100_000_000), step=100000)
        self.add_value(l, 'max_bounces', '最大交互次数', kind=int, bounds=(1, 1024), step=8)
        self.add_value(l, 'seed', '随机种子', bounds=(0, 2**32 - 1), step=1)
        self.fields['seed'].setDecimals(0)
        self.add_value(
            l,
            'cutoff',
            '权重截断阈值',
            bounds=(0, 0.999999999),
            step=0.000001,
            hint='相对于单条光线初始权重。设为 0 可关闭权重截断，剩余权重计入未解算。',
        )
        self.total_rays = label('—', 13, BLUE)
        self.total_rays.setWordWrap(True)
        self.total_rays.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        l.addWidget(self.total_rays)
        l.addWidget(note('光线数按点亮通道分别计算。交互次数包括体散射和表面交互。'))
        b = Group('采样与精度')
        v.addWidget(b)
        b.area.addWidget(
            note('观察半角越小，进入观察锥的光线越少。可增加光线数或降低接收面分辨率以减小统计噪声。')
        )
        b.area.addWidget(
            note('比较方案时，请保持接收面、观察半角、网格和光线数一致。调整随机种子可检查采样波动。')
        )
        b.area.addWidget(make_button('编辑接收面与观察角', lambda: self.show_properties(2), 'target', 'sub'))

    def add_value(
        self, layout, key, title_text, unit='', kind=None, bounds=(0, 1e8), step=0.1, hint='', color=None
    ):
        box, r = panel('input', (0, 0, 0, 0), 4, True)
        if key.startswith('mcd'):
            check = make_button('开', kind='toggle')
            check.setCheckable(True)
            check.setFixedWidth(38)
            check.clicked.connect(lambda on, k=int(key[-1]): self.toggle_channel(k, on))
            self.channel_checks.append(check)
            r.addWidget(check)
        lbl = label(title_text, 13, color or INK)
        if key == 'roi':
            self.radius_label = lbl
        lbl.setFixedWidth(71 if key.startswith('mcd') else 110)
        r.addWidget(lbl)
        if isinstance(kind, dict):
            control = Combo(kind)
            control.currentIndexChanged.connect(lambda _i, k=key: self.change_field(k))
        else:
            control = Integer() if kind == int else Decimal()
            if kind != int:
                control.setDecimals(9)
            control.setLocale(C.QLocale.c())
            control.setRange(*bounds)
            control.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
            control.setAlignment(Qt.AlignRight)
            control.setSingleStep(step)
            control.setKeyboardTracking(False)
            control.valueChanged.connect(lambda _v, k=key: self.change_field(k))
            control.lineEdit().textEdited.connect(self.pending_edit)
            control.editingFinished.connect(self.refresh)
        control.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        control.setMinimumWidth(46)
        control.setAccessibleName(title_text)
        r.addWidget(control, 1)
        if unit:
            suffix = label(unit, 12, GREY)
            if key.startswith('mcd'):
                self.source_units.append(suffix)
            suffix.setFixedWidth(34)
            suffix.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            r.addWidget(suffix)
        if hint:
            box.setToolTip(hint)
        self.fields[key] = control
        self.controls[key] = box
        layout.addWidget(box)
        if key in MATERIAL_KEYS and key != 'kind':
            self._spectral_row(layout, key, title_text)

    def _spectral_row(self, layout, key, title):
        box, body = panel('body', space=2)
        top = row(2)
        summary = small_label('', 12, GOLD)
        summary.setWordWrap(True)
        top.addWidget(summary, 1)
        clear = make_button('清除此项覆盖', lambda: self.clear_spectral(key), kind='mini')
        clear.setAccessibleName(f'清除{title}的分色覆盖')
        clear.setToolTip(f'仅清除{title}的 RGB 覆盖，三色均使用通用值。可撤销。')
        top.addWidget(clear)
        body.addLayout(top)
        values = note('')
        body.addWidget(values)
        self.spectral_rows[key] = box, summary, values
        self.clear_spectral_buttons[key] = clear
        box.hide()
        layout.addWidget(box)

    def _source(self, v):
        outer = v
        a = Group('首灯  /  RGB 光强')
        v.addWidget(a)
        h, v = a.head, a.area
        self.first_lamp_enabled = W.QCheckBox('启用首灯')
        self.first_lamp_enabled.setChecked(True)
        self.first_lamp_enabled.setToolTip('与光源阵列中的 LED 1 同步。关闭时保留各通道的光强。')
        self.first_lamp_enabled.clicked.connect(self.toggle_first_lamp)
        v.addWidget(self.first_lamp_enabled, 0, Qt.AlignLeft)
        self.page_stack.currentChanged.connect(self._source_page_changed)
        self.restore_light = make_button('恢复工程值', self.restore_mcd, kind='mini')
        self.source_units = []
        h.addWidget(self.restore_light)
        for i, name in enumerate(['R  红', 'G  绿', 'B  蓝']):
            self.add_value(
                v, 'mcd' + str(i), name, 'mcd', step=1.0, color=('#ba354a', '#128448', '#1162ca')[i]
            )
        self.light_mode = note('')
        v.addWidget(self.light_mode)
        v.addWidget(make_button('管理所有光源与配光', self.configure_sources, 'light', 'sub'))
        self.source_flux = label('—', 13, BLUE)
        v.addWidget(self.source_flux)
        a = Group('发光面与朝向')
        outer.addWidget(a)
        v = a.area
        self.add_value(
            v,
            'axis',
            '光轴方向',
            kind=AXES,
            hint='正面接收器法线沿光轴的反方向。更改光轴后请核对接收器坐标。',
        )
        self.screen_link = make_button('检查主屏位置…', self._locate_screen, 'target', 'sub')
        self.screen_link.hide()
        v.addWidget(self.screen_link)
        for i, axis in enumerate('XYZ'):
            self.add_value(v, 'source' + str(i), '中心 ' + axis, 'mm', bounds=(-1e8, 1e8), step=0.01)
        self.add_value(v, 'led_size', '封装边长', 'mm', step=0.1, hint='为 0 时按点光源计算。')
        self.add_value(v, 'rotation', '绕轴旋转', '°', bounds=(-3600.0, 3600.0), step=5.0)
        self.add_value(
            v,
            'exponent',
            '余弦指数',
            bounds=(0.01, 100.0),
            step=0.05,
            hint='轴向光强乘以 cos(θ) 的指定次方，指数为 1 时为朗伯发光。',
        )
        v.addWidget(note('默认按朗伯分布发光。请核对发光尺寸和配光参数。'))
        v.addWidget(
            note(
                '移动光源时，请将发光面放在封装外侧。若光源位于 LED 封装内，先把该封装设为“忽略”，以免遮挡发光面。',
                True,
            )
        )

    def _detector(self, v):
        outer = v
        faces = Group('零件面接收器')
        v.addWidget(faces)
        self.pick_receiver = make_button('在三维模型上选面', None, 'target', 'sub')
        self.pick_receiver.setCheckable(True)
        self.pick_receiver.toggled.connect(self._receiver_mode)
        self.batch_faces = {}  # (part, CAD id) -> local triangles, in pick order
        self.batch_pick = make_button('连续选面', kind='sub')
        self.batch_pick.setCheckable(True)
        self.batch_pick.setToolTip('连续单击多个 CAD 面，统一添加照度与光通量测量。再次单击可移出本次选择。')
        self.batch_pick.toggled.connect(self._batch_mode)
        self.cancel_pick = W.QShortcut(G.QKeySequence(Qt.Key_Escape), self)
        self.cancel_pick.setEnabled(False)
        self.cancel_pick.activated.connect(self._cancel_receiver_pick)
        self.receiver_note = note('也可右键单击零件表面，选择“设为面接收器”。')
        buttons = row(5)
        self.batch_apply = make_button('应用所选', self._apply_batch, 'check', 'run')
        self.batch_apply.hide()
        buttons.addWidget(self.pick_receiver, 3)
        buttons.addWidget(self.batch_pick, 2)
        buttons.addWidget(self.batch_apply, 3)
        faces.area.addLayout(buttons)
        self.batch_box, batch = panel(space=6)
        self.batch_box.hide()
        self.batch_summary = note('')
        batch.addWidget(self.batch_summary)
        options = row(6)
        self.batch_incident = W.QCheckBox('入射照度')
        self.batch_flux = W.QCheckBox('光通量与吸收')
        for option in (self.batch_incident, self.batch_flux):
            option.setChecked(True)
            option.toggled.connect(self._batch_summary)
            options.addWidget(option)
        batch.addLayout(options)
        actions = row(4)
        self.batch_back = make_button('撤回上一面', self._batch_back, 'undo', 'mini')
        actions.addWidget(note('仅补充缺失的测量。'), 1)
        actions.addWidget(self.batch_back)
        batch.addLayout(actions)
        self.batch_warning = note('', True)
        batch.addWidget(self.batch_warning)
        faces.area.addWidget(self.batch_box)
        faces.area.addWidget(self.receiver_note)
        transport = make_button('介质、接触与接收器…', self.transport_setup, 'cube', 'sub')
        self.actions.extend([self.pick_receiver, self.batch_pick, transport])
        v.addWidget(transport)
        a = Group('接收面位置')
        v.addWidget(a)
        v = a.area
        self.plane_note = note('坐标轴与光源方向联动。')
        v.addWidget(self.plane_note)
        self.screen_warning = note('', True)
        self.screen_warning.hide()
        self.fix_screen_button = make_button('将主屏移至外侧', self._move_screen_outside, 'target', 'sub')
        self.fix_screen_button.hide()
        v.addWidget(self.screen_warning)
        v.addWidget(self.fix_screen_button)
        for i, axis in enumerate('XYZ'):
            self.add_value(v, 'detector' + str(i), '中心 ' + axis, 'mm', bounds=(-1e8, 1e8), step=0.01)
        self.add_value(v, 'width', '接收面边长', 'mm', step=0.5)
        b = Group('评价区与采样')
        outer.addWidget(b)
        v = b.area
        self.add_value(v, 'roi_mode', '评价区形状', kind={'circle': '中心圆形'})
        self.add_value(
            v, 'roi', '评价区半径', 'mm', step=0.1, hint='以接收面中心为圆心，虚线圆内用于均匀度评价。'
        )
        self.sight_box = W.QWidget()
        sight_layout = W.QVBoxLayout(self.sight_box)
        sight_layout.setContentsMargins(2, 1, 2, 1)
        self.sight_toggle = W.QCheckBox('仅评价无遮挡区域（首灯中心）')
        self.sight_toggle.setToolTip('从首灯中心向参考面投影不透明实体。只影响统计区域，保留反射、散射及全部光路。')
        self.sight_toggle.toggled.connect(self.change_sight)
        sight_layout.addWidget(self.sight_toggle)
        self.sight_row, sight_line = panel('input', (0, 0, 0, 0), 4, True)
        self.sight_label = label('参考面', 13, INK)
        sight_line.addWidget(self.sight_label)
        self.sight_plane = Decimal()
        self.sight_plane.setRange(-1e8, 1e8)
        self.sight_plane.setDecimals(7)
        self.sight_plane.setSingleStep(0.05)
        self.sight_plane.setKeyboardTracking(False)
        self.sight_plane.setAccessibleName('参考面世界坐标')
        self.sight_plane.setToolTip('填入参考平面的世界坐标。比较不同结构时请保持不变。')
        self.sight_plane.valueChanged.connect(self.change_sight)
        self.sight_plane.lineEdit().textEdited.connect(self.pending_edit)
        self.sight_plane.editingFinished.connect(self.refresh)
        sight_line.addWidget(self.sight_plane, 1)
        sight_line.addWidget(label('mm', 12, GREY))
        sight_layout.addWidget(self.sight_row)
        v.addWidget(self.sight_box)
        self.add_value(v, 'angle', '观察半角', '°', bounds=(0.000001, 90), step=1.0)
        self.add_value(v, 'pixels', '每边像素数', 'px', kind=int, bounds=(3, 2048), step=10)
        self.camera_link = make_button('观察设置', self.configure_camera, 'target', 'sub')
        v.addWidget(self.camera_link)
        v.addWidget(note('分布图显示原始像素，均匀度和变异系数按评价区内约 1 mm 分区统计。'))

    def _check_screen(self):
        conflict = screen_clearance(self.project, self.parts)
        self.screen_link.setVisible(bool(conflict))
        self.screen_warning.setVisible(bool(conflict))
        self.fix_screen_button.setVisible(bool(conflict))
        if conflict:
            self.screen_link.setText('主屏与入射面冲突 · 前往修复' if conflict.faces else '主屏未越过装配 · 检查位置')
            self.screen_link.setToolTip(conflict.details)
            self.screen_warning.setText(conflict.message)
            self.screen_warning.setToolTip(conflict.details)
            self.fix_screen_button.setText(
                f"移至外侧  ·  {'XYZ'[conflict.axis]} = {conflict.target:.9g} mm")
            self.fix_screen_button.setToolTip(conflict.details)
        self.screen_conflict = conflict

    def _locate_screen(self):
        self.show_properties(2)
        page = self.page_stack.widget(2)
        page.ensureWidgetVisible(self.fix_screen_button, 0, 90)

    def _screen_ready(self):
        if self.screen_conflict and self.screen_conflict.faces:
            self._locate_screen()
            self.mark('主屏与入射面冲突  ·  请调整接收器位置', GOLD, self.screen_conflict.details)
            return False
        return True

    def _move_screen_outside(self):
        self.commit()
        conflict = screen_clearance(self.project, self.parts)
        if conflict:
            updated = deepcopy(self.project)
            move_screen_outside(updated, conflict)
            self.project = updated
            self.reload_edit()
            self.append_log('已移动接收屏，可撤销。' + conflict.message)

    def _workspace(self):
        box, v = panel()
        box.setMinimumWidth(480)
        head, h = panel('pagebar', (0, 0, 5, 0), 1, True)
        head.setFixedHeight(34)
        self.pages = pages = W.QTabBar()
        pages.setDrawBase(False)
        pages.setExpanding(False)
        pages.setUsesScrollButtons(True)
        pages.setIconSize(C.QSize(16, 16))
        for i, (title, sym) in enumerate(
            [('三维模型', 'cube'), ('接收面', 'map'), ('分布剖面', 'plot'), ('方案对比', 'compare')]
        ):
            pages.addTab(icon(sym), title)
            pages.setTabToolTip(i, shortcut_hint(f'{title}   Ctrl+{i+1}'))
        pages.setFixedHeight(34)
        pages.setStyleSheet('QTabBar::tab {padding:6px 8px;}')
        pages.tabBarDoubleClicked.connect(lambda idx: self.focus_view() if idx >= 0 else None)
        h.addWidget(pages, 1)
        self.panel_toggles = []
        for i, (sym, title) in enumerate(
            [
                ('panel', '工程树   F6'),
                ('bottom', '输出面板   F8'),
                ('right', '属性编辑器   F7'),
                ('focus', '专注视图   F11'),
            ]
        ):
            b = tool(
                sym,
                title,
                self.focus_view if i == 3 else lambda _, k=[0, 2, 1][i]: self.toggle_panel(k),
                color=GREY,
            )
            self.panel_toggles.append(b)
            h.addWidget(b)
        v.addWidget(head)
        self.stale_note = small_label('', 12, GOLD)
        self.stale_note.setStyleSheet('color:#874200;background:#fff0d4;padding:4px 12px;font-size:12px;')
        self.stale_note.hide()
        v.addWidget(self.stale_note)
        self.vertical = split(Qt.Vertical)
        self.documents = W.QStackedWidget()
        self.documents.setMinimumHeight(220)
        self.documents.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.documents.addWidget(self._cad())
        self.documents.addWidget(self._map())
        self.documents.addWidget(self._profile())
        self.comparison = ComparePanel()
        self.documents.addWidget(self.comparison)
        self.vertical.addWidget(self.documents)
        self.output = self._output()
        self.vertical.addWidget(self.output)
        v.addWidget(self.vertical, 1)
        pages.currentChanged.connect(self.page_changed)
        return box

    def _cad(self):
        box, v = panel()
        self.start_page = StartPage(self)
        v.addWidget(self.start_page, 1)
        self.view = Viewport()
        self.view.hide()
        self.view.setAccessibleName('三维装配  ·  左键旋转，右键单击打开菜单，右键拖动平移，滚轮缩放')
        self.view.picked.connect(self.select_by_view)
        self.view.facePicked.connect(self.face_selected)
        self.view.receiverPicked.connect(self.receiver_selected)
        self.view.contextRequested.connect(self.part_menu)
        self.view.setToolTip('右键单击可设置面接收器、编辑材料或隐藏零件，右键拖动平移。Shift + 单击编辑表面属性。')
        overlay = W.QVBoxLayout(self.view)
        overlay.setContentsMargins(15, 12, 12, 10)
        self.view_info = label('正交投影', 12, GREY)
        self.view_info.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.exit_face = make_button('返回装配  Esc', self._clear_receiver_focus, kind='mini')
        self.exit_face.hide()
        self.exit_face_key = W.QShortcut(G.QKeySequence(Qt.Key_Escape), self)
        self.exit_face_key.setEnabled(False)
        self.exit_face_key.activated.connect(self._clear_receiver_focus)
        self._focused_surface = None
        info = row(9)
        info.addWidget(self.exit_face)
        info.addWidget(self.view_info)
        info.addStretch()
        overlay.addLayout(info)
        overlay.addStretch()
        v.addWidget(self.view, 1)
        tools, h = panel('subbar', (8, 0, 8, 0), 7, True)
        self.view_tools = tools
        tools.hide()
        tools.setFixedHeight(38)
        self.cut = choice({2: 'Z 剖切', 0: 'X 剖切', 1: 'Y 剖切', -1: '完整模型'}, 89)
        self.ray_limit = choice(
            {0: '隐藏光线', 12: '12 条光线', 48: '48 条光线', 96: '96 条光线', 384: '全部样本'}, 101
        )
        self.ray_limit.setCurrentIndex(2)
        self._with_overlay = False
        self._ray_limits = {False: self.ray_limit.currentData(), True: 0}
        self.ray_limit.setToolTip('仅改变抽样光路的显示数量。红、绿、蓝对应三个发光通道。')
        h.addWidget(self.cut)
        self.slider = W.QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(500)
        self.slider.setToolTip('剖切只影响显示，不改变求解几何。')
        h.addWidget(self.slider, 1)
        self.cut_label = label('0 mm', 12, BLUE)
        self.cut_label.setFixedWidth(68)
        h.addWidget(self.cut_label)
        h.addWidget(divider(True, 20))
        self.receiver_layer = choice({'off': '关闭叠加', 'incident': '入射照度',
                                      'flux': '面光通量', 'absorbed': '面吸收量'}, 104)
        self._receiver_modes = []
        self.receiver_layer.setAccessibleName('接收面结果叠加')
        self.receiver_layer.setToolTip('同时显示各接收面的照度云图，共用色标。也可按整面光通量或吸收量着色。悬停可读数。')
        self.receiver_layer.setEnabled(False)
        h.addWidget(self.receiver_layer)
        h.addWidget(self.ray_limit)
        self.plane_button = plane = tool('target', '显示接收面', self.toggle_plane)
        plane.setCheckable(True)
        plane.setChecked(self.view.plane_visible)
        h.addWidget(plane)
        v.addWidget(tools)
        self.cut.currentIndexChanged.connect(self.view_settings)
        self.slider.sliderMoved.connect(self.view.preview_motion)
        self.slider.sliderReleased.connect(self.view.finish_motion)
        self.slider.valueChanged.connect(self.view_settings)
        self.ray_limit.currentIndexChanged.connect(self.view_settings)
        self.receiver_layer.currentIndexChanged.connect(self.view_settings)
        return box

    def _map(self):
        box, v = panel()
        header, r = panel('subbar', (10, 6, 9, 6), 6, True)
        self.map_mode = choice(MAPS, 130)
        self._map_faces = []
        self.scale = choice({False: '线性色标', True: '对数色标'}, 100)
        self.circle = make_button('评价区', self.draw_heat, kind='toggle')
        self.circle.setCheckable(True)
        self.circle.setChecked(True)
        self.circle.setToolTip('显示或隐藏评价区轮廓')
        for w in [self.map_mode, self.scale, self.circle]:
            r.addWidget(w)
        r.addStretch()
        self.lt_button=tool('compare','导入 LightTools 接收器并比较入射照度',self.lighttools,'LightTools')
        self.actions.append(self.lt_button)
        r.addWidget(self.lt_button)
        self.export_image = tool('export', '导出当前分布图', lambda: self.export_result('png'), 'PNG')
        r.addWidget(self.export_image)
        v.addWidget(header)
        self.heat = Canvas()
        self.heat.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.heat.setCursor(Qt.CrossCursor)
        self.heat.mpl_connect('motion_notify_event', self.probe)
        self.heat.mpl_connect('figure_leave_event', self.probe)
        self.map_mode.currentIndexChanged.connect(self.draw_charts)
        self.map_mode.currentIndexChanged.connect(self._export_labels)
        self.scale.currentIndexChanged.connect(self.draw_heat)
        self.scale.currentIndexChanged.connect(self.view_settings)
        v.addWidget(self.heat, 1)
        self.hover = small_label('运行后可读取像素值')
        self.hover.setAlignment(Qt.AlignCenter)
        self.hover.setFixedHeight(27)
        v.addWidget(self.hover)
        return box

    def _profile(self):
        box, v = panel()
        header, r = panel('subbar', (10, 6, 9, 6), 8, True)
        self.profile_mode = choice(MAPS, 121)
        self.profile_mode.currentIndexChanged.connect(self.map_mode.setCurrentIndex)
        self.map_mode.currentIndexChanged.connect(self.profile_mode.setCurrentIndex)
        self.method = choice({'radial': '径向平均', 'centre': '中心线', 'smooth': '邻线平均'}, 109)
        self.method.setToolTip('径向平均取一像素宽圆环的均值。邻线平均取中心及相邻两侧各两条线的均值。')
        self.method.currentIndexChanged.connect(self.draw_profile)
        self.first = label('━  X', 12, BLUE)
        self.second = label('━  Z', 12, GOLD)
        for w in [self.profile_mode, self.method, self.first, self.second]:
            r.addWidget(w)
        r.addStretch()
        self.export_profile = tool('export', '导出当前剖面数据', lambda: self.export_result('profile'), 'CSV')
        r.addWidget(self.export_profile)
        v.addWidget(header)
        self.profile = Canvas()
        self.profile.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        v.addWidget(self.profile, 1)
        return box

    def _output(self):
        box, v = panel()
        box.setMinimumHeight(131)
        head, r = panel('pagebar', (0, 0, 4, 0), 3, True)
        self.out_tabs = t = W.QTabBar()
        t.setExpanding(False)
        t.setDrawBase(False)
        for sym, name in [('power', '结果摘要'), ('bars', '零件通量'), ('log', '求解日志'), ('target','接收器')]:
            t.addTab(icon(sym), name)
        r.addWidget(t, 1)
        r.addWidget(tool('down', '收起输出面板   F8', lambda: self.toggle_panel(2)))
        v.addWidget(head)
        self.out_pages = pages = W.QStackedWidget()
        pages.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        t.currentChanged.connect(pages.setCurrentIndex)
        v.addWidget(pages, 1)
        summary, h = panel('body', (13, 7, 14, 7), 14, True)
        self.spark = Spark()
        self.spark.clicked.connect(lambda: self.open_preview(2))
        h.addWidget(self.spark, 10)
        line = divider()
        line.setMinimumHeight(0)
        line.setMaximumHeight(65535)
        line.setFixedWidth(1)
        h.addWidget(line)
        power, area = panel('body', space=2)
        h.addWidget(power, 11)
        rr = row()
        rr.addWidget(label('光通量分配', 12, INK, 600))
        rr.addStretch()
        self.energy = label('—', 12)
        rr.addWidget(self.energy)
        area.addLayout(rr)
        for key, title, color in [
            ('captured', '接收', '#1775d8'),
            ('escaped', '逸出', '#18a495'),
            ('absorbed', '吸收', '#e89230'),
            ('truncated', '截断', '#9377cc'),
        ]:
            rr = row(6)
            rr.addWidget(label(title, 12))
            bar = W.QProgressBar()
            bar.setFixedHeight(6)
            bar.setTextVisible(False)
            bar.setRange(0, 10000)
            bar.setValue(0)
            bar.setStyleSheet(f'QProgressBar::chunk{{background:{color};border-radius:2px;}}')
            rr.addWidget(bar, 1)
            lm = label('—', 12, GREY, family='Segoe UI')
            pct = label('—', 12, INK, 600, 'Segoe UI')
            for w, width in [(lm, 78), (pct, 48)]:
                w.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
                w.setFixedWidth(width)
                rr.addWidget(w)
            area.addLayout(rr, 1)
            self.losses[key] = bar, lm, pct
        self.contributions = small_label('等待求解')
        self.contributions.setToolTip('经过体散射后被接收的光通量。')
        area.addWidget(self.contributions)
        pages.addWidget(summary)
        self.absorbed = W.QTableWidget(0, 9)
        self.absorbed.setHorizontalHeaderLabels(['零件名称','材料','总吸收 lm','占发射量','入射 lm','反射 lm','透射 lm','表面吸收 lm','未解算 lm'])
        self.absorbed.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.absorbed.verticalHeader().hide()
        self.absorbed.verticalHeader().setDefaultSectionSize(25)
        self.absorbed.setAlternatingRowColors(True)
        self.absorbed.setShowGrid(False)
        self.absorbed.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.absorbed.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.absorbed.cellDoubleClicked.connect(lambda i, _: self.select_by_view(i))
        self.absorbed.setToolTip('双击选择零件。入射、反射和透射按各次命中累计，可能大于发射量。总吸收包含体吸收。')
        self.absorbed.horizontalHeader().setMinimumSectionSize(83)
        self.absorbed.horizontalHeader().setSectionResizeMode(0,W.QHeaderView.ResizeToContents)
        pages.addWidget(self.absorbed)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(900)
        self.log.setStyleSheet(
            'border:0; padding:4px 10px; background:#f9fbfe; color:#28415f; font-size:12px;'
        )
        pages.addWidget(self.log)
        self.receivers=W.QTableWidget(0,6)
        self.receivers.setHorizontalHeaderLabels(
            ['接收器 / CAD 面','测量方式','累计光通量 lm','表面吸收 lm','均匀度 P10/P90','监测名称'])
        self.receivers.horizontalHeader().setMinimumSectionSize(112)
        self.receivers.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.receivers.verticalHeader().hide()
        self.receivers.setAlternatingRowColors(True)
        self.receivers.setShowGrid(False)
        self.receivers.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.receivers.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.receivers.setToolTip('入射量包含多次命中，不能相加作能量守恒。双击表面照度或监测行单独查看该面，Esc 返回。其余照度和亮度行打开二维图。')
        self.receivers.cellDoubleClicked.connect(self.show_receiver)
        pages.addWidget(self.receivers)
        return box

    def _footer(self):
        foot, r = panel('foot', (10, 0, 12, 0), 7, True)
        foot.setFixedHeight(27)
        r.addWidget(pict('chip', 15))
        self.device = label('等待运行', 12, INK)
        r.addWidget(self.device)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedSize(80, 4)
        self.progress.hide()
        r.addWidget(self.progress)
        r.addWidget(divider(True, 16))
        r.addWidget(pict('warn', 15))
        self.calibration = label('材料参数待标定', 12, GOLD)
        r.addWidget(self.calibration)
        self.status = small_label('')
        self.status.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        r.addWidget(self.status, 1)
        return foot

    def append_log(self, text):
        self.log.appendPlainText(C.QTime.currentTime().toString('HH:mm:ss') + '     ' + text)

    def show_output(self, k):
        if self.output.isHidden():
            self.toggle_panel(2)
        self.out_tabs.setCurrentIndex(k)

    def reset_layout(self):
        self.fixed_layout = None
        for pane in (self.left, self.right, self.output):
            pane.show()
        w, h = self.width(), self.height()
        l = min(264, max(210, int(w * 0.163)))
        r = min(323, max(283, int(w * 0.202)))
        self.horizontal.setSizes([l, max(480, w - l - r - 6), r])
        height = max(470, h - 128)
        d = max(141, min(200, int(height * 0.216)))
        self.vertical.setSizes([height - d - 3, d])
        p = max(138, min(302, int(height * 0.325)))
        self.right_split.setSizes([height - p - 37, p])
        for sp, stretch in [
            (self.horizontal, [0, 1, 0]),
            (self.vertical, [1, 0]),
            (self.right_split, [1, 0]),
        ]:
            for i, x in enumerate(stretch):
                sp.setStretchFactor(i, x)

    def toggle_panel(self, k):
        self.fixed_layout = None
        pane = (self.left, self.right, self.output)[k]
        pane.setVisible(pane.isHidden())

    def focus_view(self):
        panes = [self.left, self.right, self.output]
        if self.fixed_layout is not None or all(w.isHidden() for w in panes):
            for w, visible in zip(panes, self.fixed_layout or [True] * 3):
                w.setVisible(visible)
            self.fixed_layout = None
        else:
            self.fixed_layout = [not w.isHidden() for w in panes]
            for w in panes:
                w.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'ribbon'):
            size = min(70, max(49, (event.size().width() - 225) // len(self.ribbon)))
            compact = {
                '导入模型': '导入',
                '零件材料': '材料',
                'RGB 光源': '光源',
                '追迹设置': '追迹',
                '适配窗口': '适配',
                '方案对比': '对比',
                '导出结果': '导出',
            }
            for b in self.ribbon:
                b.setFixedWidth(size)
                title = b.property('fullText')
                b.setText(compact.get(title, title) if size < 67 else title)
            self.doc.setMaximumWidth(145 if event.size().width() < 1200 else 265)

    def open_preview(self, index):
        self.map_mode.setCurrentIndex(0)
        if index == 1:
            self.scale.setCurrentIndex(0)
        if index == 2:
            self.method.setCurrentIndex(0)
        self.pages.setCurrentIndex(index)

    def page_changed(self, index):
        self.documents.setCurrentIndex(index)
        if index != 0:
            self._clear_receiver_focus()
        if index != 0 or self.batch_pick.isChecked():
            self._receiver_page_changed()
        if index == 3:
            self.sync_compare()
        if index == 1:
            self.draw_heat()
        if index == 2:
            self.draw_profile()

    def sync_compare(self):
        if self.compare_dirty:
            self.comparison.set_current(
                self.cfg,
                self.result,
                self.current_name,
                stale=self.result is not None and (self.project != self.cfg or self.edit_pending),
            )
            self.compare_dirty = False

    def pin_current(self):
        self.commit()
        if not self.result or self.project != self.cfg or self.worker:
            return
        self.sync_compare()
        if self.comparison.pin_current():
            self.pages.setCurrentIndex(3)
            self.append_log('固定参考结果  ·  ' + self.current_name)

    def toggle_plane(self, visible):
        self.view.plane_visible = visible
        self.view.update()

    def orient(self, name):
        self._clear_receiver_focus()
        self.pages.setCurrentIndex(0)
        self.view.orient(name)

    def toggle_section(self, on):
        self.pages.setCurrentIndex(0)
        self.cut.setCurrentIndex(self.cut.findData(self.last_clip if on else -1))

    def toggle_paths(self, on):
        self.pages.setCurrentIndex(0)
        self.ray_limit.setCurrentIndex(self.ray_limit.findData(self.last_rays if on else 0))

    def _prepare_receiver_layers(self, preserve):
        layers = self.receiver_layer
        available = []
        if self.result and 'incident_grid' in self.result and self.cfg.get('incident_face'):
            available.append('incident')
        if self.result and self.cfg.get('watch_faces'):
            available.extend(['flux', 'absorbed'])
        # Prefer a new spatial map. Preserve an explicit off choice on re-runs.
        mode = layers.currentData()
        new_map = 'incident' in available and 'incident' not in self._receiver_modes
        if not preserve or not self._receiver_modes or (mode != 'off' and (mode not in available or new_map)):
            mode = available[0] if available else 'off'
        self._receiver_modes = available
        with C.QSignalBlocker(layers):
            for i in range(1, layers.count()):
                layers.model().item(i).setEnabled(layers.itemData(i) in available)
            layers.setCurrentIndex(layers.findData(mode))

    def view_settings(self):
        self.view.clip_axis = index = int(self.cut.currentData())
        self.view.clip_fraction = fraction = self.slider.value() / 1000.0
        valid = self.result is not None and not self.edit_pending and self.cfg == self.project
        can_overlay = bool(valid and self._receiver_modes)
        self.receiver_layer.setEnabled(can_overlay)
        mode = self.receiver_layer.currentData() if can_overlay else 'off'
        focused = self.view.focused_face
        if focused and (not valid or not self.view._layer or self.view._layer.mode != mode):
            self._clear_receiver_focus()
            return
        for control in (self.cut, self.plane_button, self.slice_btn):
            control.setEnabled(not focused and bool(self.parts))
        self.slider.setEnabled(index >= 0 and not focused)
        self.view.set_receiver_layer(mode, self.scale.currentData())
        # Keep the field unobstructed on first use, then remember the user's
        # path count separately for the CAD and receiver views.
        if self._with_overlay != (mode != 'off'):
            self._ray_limits[self._with_overlay] = self.ray_limit.currentData()
            self._with_overlay = mode != 'off'
            with C.QSignalBlocker(self.ray_limit):
                self.ray_limit.setCurrentIndex(self.ray_limit.findData(self._ray_limits[self._with_overlay]))
        limit = int(self.ray_limit.currentData())
        self.view.ray_count = limit if valid else 0
        if index >= 0:
            self.last_clip = index
        if limit:
            self.last_rays = limit
        self.slice_btn.setChecked(index >= 0)
        self.ray_btn.setChecked(bool(limit) and valid)
        self.ray_btn.setEnabled(valid and not focused)
        self.ray_limit.setEnabled(valid and not focused)
        self.cut_label.setText(
            '关闭'
            if index < 0
            else f'{self.view.lo[index]+self.view.span[index]*fraction:.3g} mm' if self.parts else '—'
        )
        self.view_info.setText(
            '请单击要优化的 CAD 平面    ·    Esc 取消' if self.picking_optimization else
            f'连续选面 · 已选 {len(self.batch_faces)} 面 · 再点移除 · Esc 取消'
            if self.view.receiver_mode and self.batch_pick.isChecked() else
            '请单击零件表面设置接收器    ·    Esc 取消' if self.view.receiver_mode else
            '正交投影    /    '
            + self.cut.currentText()
            + '    /    mm'
            + ('    ·    结果待重算' if self.result is not None and not valid else '')
        )
        if focused:
            info = '单面查看    零件 %d · 面 %d' % focused
            if self._focused_surface is not None:
                face = self.result['incident_results'][self._focused_surface]
                info += f"    {face['area_mm2']:.5g} mm²    均值 {face['metrics_lx']['mean']:,.5g} lx"
            self.view_info.setText(info)
        self.view.update()

    def set_field(self, key, value):
        control = self.fields[key]
        if isinstance(control, Combo):
            index = control.findData(value)
            if index < 0:
                raise ValueError(f'{key} 选项无效')
            control.setCurrentIndex(index)
        else:
            control.setValue(value)

    def change_sight(self, *_):
        if self.loading or self.project is None or self.project.get('roi_mode') != 'face':
            return
        cfg = self.project
        cfg['roi_face']['sight'] = dict(enabled=self.sight_toggle.isChecked(), axis=cfg['axis'],
                                         plane=self.sight_plane.value())
        from assembly import face_label
        combo = self.fields['roi_mode']
        combo.setItemData(combo.findData('face'), face_label(cfg), Qt.ToolTipRole)
        self.source_details()
        self.refresh()

    def change_field(self, key):
        if self.loading or self.project is None:
            return
        ctl = self.fields[key]
        value = ctl.currentData() if isinstance(ctl, Combo) else ctl.value()
        if key == 'seed':
            value = int(value)
        if key in MATERIAL_KEYS:
            self.project['materials'][self.selection][key] = value
            self.material_details()
            if key == 'kind':
                self.row_labels(self.selection)
                self.filter_parts(self.search.text())
                self.view.materials(self.project['materials'])
                self._check_screen()
        else:
            if key[-1].isdigit():
                idx = int(key[-1])
                self.project[key[:-1]][idx] = value
                if key.startswith('mcd') and value > 0:
                    self.previous_mcd[idx] = value
            else:
                self.project[key] = value
                if key == 'auto_mode' and value == 'adaptive':
                    for option, default in adaptive.DEFAULTS.items():
                        self.project.setdefault(option, default)
                if key in ('auto_min', 'auto_max'):
                    # Keep a pair of valid bounds even when the user switches
                    # straight back to fixed mode. Both changes undo together.
                    self.batch_adjustment.hide()
                    if self.fields['auto_min'].value() > self.fields['auto_max'].value():
                        peer = 'auto_max' if key == 'auto_min' else 'auto_min'
                        other = self.fields[peer]
                        with C.QSignalBlocker(other):
                            other.setValue(value)
                        self.project[peer] = value
                        self.batch_adjustment.setText(
                            f'已同步将{other.accessibleName()}调整为 {value}，以保持批次范围有效。'
                        )
                        self.batch_adjustment.show()
            self.source_details()
            if key == 'axis' or key.startswith('detector'):
                self._check_screen()
        self.refresh()

    def pending_edit(self):
        if not self.loading:
            self.edit_pending = True
            self._show_stale(self.result is not None)
            self.view_settings()
            self.gate(False)
            self.mark('参数编辑中', GOLD)

    def commit(self):
        if self.sight_plane.hasFocus():
            self.sight_plane.interpretText()
        for f in self.fields.values():
            if isinstance(f, W.QAbstractSpinBox) and f.hasFocus():
                f.interpretText()

    def source_details(self):
        cfg = self.project
        automatic = cfg.get('auto_mode') == 'adaptive'
        if not automatic or self.loading:
            self.batch_adjustment.hide()
        self.controls['rays'].setVisible(not automatic)
        for key in adaptive.DEFAULTS:
            if key != 'auto_mode':
                self.controls[key].setVisible(automatic)
        self.auto_hint.setVisible(automatic)
        enabled = cfg.get('enabled', True)
        self.first_lamp_enabled.setChecked(enabled)
        for i, value in enumerate(cfg['mcd']):
            self.controls[f'mcd{i}'].setEnabled(enabled)
            self.channel_checks[i].setChecked(enabled and value > 0)
            self.channel_checks[i].setText(('开' if value > 0 else '关') if enabled else '暂停')
        try:
            flux, count = source_summary(cfg)
            self.source_flux.setText(f'所有灯合计   {flux:.5g} lm')
            self.source_flux.setToolTip('')
            self.total_rays.setText(f'{count} 个通道  ·  {adaptive.ray_budget(cfg, count)}')
        except (ValueError, OSError) as e:
            self.source_flux.setText('光源数据无效，请检查配光文件')
            self.source_flux.setToolTip(str(e))
            self.total_rays.setText('光源待检查')
        mode = cfg.get('source_mode', 'cosine')
        weighted=mode=='rays' or (mode=='angular' and cfg.get('angle_flux_lm') is not None)
        self.restore_light.setEnabled(enabled and not weighted)
        for unit in self.source_units:
            unit.setText('权重' if weighted else 'mcd')
        description = {'cosine': '余弦配光', 'angular': '文件配光', 'rays': '光线文件，RGB 数值仅作比例'}[
            mode
        ]
        if mode=='angular':
            description += '，'+{'zero':'缺角留空','hold':'首值补齐','strict':'严格检查'}[cfg.get('angle_policy','strict')]
            if weighted:
                description+=f"，总通量 {cfg['angle_flux_lm']:g} lm"
        if not enabled:
            description += '，首灯已关闭，勾选「启用首灯」可恢复光强'
        self.light_mode.setText(f"共 {1+len(cfg.get('extra_sources',[]))} 颗灯。首灯采用{description}。")
        self.controls['exponent'].setEnabled(mode == 'cosine')
        self.controls['led_size'].setEnabled(mode != 'rays')
        self.fields['angle'].setEnabled(not camera(cfg)['enabled'])
        self.camera_link.setText(measurement_name(cfg) + '   …')
        if hasattr(self, 'nodes'):
            self.nodes[1].setText(0, f"RGB 光源  ({1+len(cfg.get('extra_sources',[]))})")
            self.nodes[2].setText(0, '接收器  ·  有限入瞳' if camera(cfg)['enabled'] else '接收器')
        u, v = axes_of(cfg)
        self.plane_note.setText(f"光轴 {cfg['axis']}，横向 {u}，纵向 {v}。坐标单位为毫米。")
        bindings = {(f['part'], f['id']): ['照度'] for f in incident_faces(cfg)}
        for f in cfg.get('watch_faces', []):
            bindings.setdefault((f['part'], f['id']), []).append('光通量')
        lines = [f"零件 {i} · 面 {fid}　{' / '.join(kinds)}" for (i, fid), kinds in bindings.items()]
        summary = lines[:3]
        if len(lines) > 3:
            summary.append(f'另有 {len(lines)-3} 项，详见接收与监测。')
        self.receiver_note.setText('\n'.join(summary) or '也可右键单击零件表面，选择“设为面接收器”。')
        self.receiver_note.setToolTip('\n'.join(lines[:12]))
        face = cfg['roi_mode'] == 'face'
        self.controls['roi'].setVisible(cfg['roi_mode'] in ('circle', 'face'))
        self.sight_box.setVisible(face)
        self.sight_row.setVisible(self.sight_toggle.isChecked())
        self.sight_label.setText('参考面 ' + cfg['axis'][1] + ' 坐标')
        self.radius_label.setText('中心分区基准半径' if face else '评价区半径')
        self.controls['roi'].setToolTip(
            '面投影决定评价范围。中心取接收面中心 15% 基准半径内，外圈取 75% 基准半径以外。'
            if face else '以接收面中心为圆心，虚线圆内用于均匀度评价。')

    def _source_page_changed(self, index):
        self.view.editing_source = index == 1
        self.view.update()

    def toggle_first_lamp(self, enabled):
        if self.project is None or self.loading or self.worker:
            return
        if enabled and 'enabled' not in (self.cfg or self.saved or {}):
            self.project.pop('enabled', None)
        else:
            self.project['enabled'] = enabled
        self.source_details()
        self.refresh()

    def toggle_channel(self, k, on):
        self.fields[f'mcd{k}'].setValue(self.previous_mcd[k] if on else 0.0)

    def restore_mcd(self):
        if self.saved is None:
            return
        for k, value in enumerate(self.saved['mcd']):
            self.fields[f'mcd{k}'].setValue(value)

    def display_name(self, i):
        return f"#{i}  {self.project['materials'][i]['name']}"

    def clear_spectral(self, key):
        """Switch a single optical property to its shared value, with one undo."""
        if self.worker or not self.parts:
            return
        self.commit()
        material = self.project['materials'][self.selection]
        spectral = material.get('spectral', {})
        for channel, overrides in list(spectral.items()):
            overrides.pop(key, None)
            if not overrides:
                del spectral[channel]
        if not spectral:
            material.pop('spectral', None)
        self.material_details()
        self.refresh()
        self.fields[key].setFocus()
        self.fields[key].selectAll()

    def _spectral_details(self, material):
        spectral = material.get('spectral', {})
        active = {channel for lamp in [self.project, *self.project.get('extra_sources', [])]
                  if lamp.get('enabled', True)
                  for channel, power in zip('RGB', lamp['mcd']) if power > 0}
        for key, (box, summary, values) in self.spectral_rows.items():
            covered = ''.join(ch for ch in 'RGB' if key in spectral.get(ch, {}))
            inherits = ''.join(ch for ch in 'RGB' if ch not in covered)
            self.fields[key].setEnabled(bool(inherits))
            box.setVisible(bool(covered) and not self.controls[key].isHidden())
            if not covered:
                continue
            if not inherits:
                summary.setText('RGB 分色生效，通用值未使用')
            elif active and active.isdisjoint(inherits):
                summary.setText(f'通用值只供 {inherits} 使用，当前未点亮')
            else:
                summary.setText(f'{covered} 分色生效，{inherits} 用通用值')
            actual = '   '.join(f"{ch}\u00a0{spectral.get(ch, {}).get(key, material[key]):.9g}" for ch in 'RGB')
            values.setText(actual)
            box.setToolTip(actual)

    def material_details(self):
        i = self.selection
        m = self.project['materials'][i]
        source = m.get('library_name', '')
        self.material_source.setVisible(bool(source))
        self.material_source.setText('来源材料  ·  ' + source)
        self.material_source.setToolTip(source + '\n工程保存独立的参数副本，修改个人库不会改变已有工程。')
        glass = m['kind'] == 'glass'
        for key in ('rho', 'specular'):
            self.controls[key].setVisible(m['kind'] == 'opaque')
        for key in ('ior', 'mu_s', 'mu_a', 'loading', 'g'):
            self.controls[key].setVisible(glass)
        self.diffuser.setVisible(glass)
        self._spectral_details(m)
        rgb = [dict(m, **m.get('spectral', {}).get(ch, {})) for ch in 'RGB']
        scattering = [value['loading'] * value['mu_s'] / 3 for value in rgb]
        estimate = (f'{scattering[0]:.5g}' if len(set(scattering)) == 1 else
                    '  '.join(f'{ch} {value:.5g}' for ch, value in zip('RGB', scattering)))
        self.effective.setText(f'估算散射系数   {estimate} mm⁻¹')
        if glass:
            self.mat_note.setText('散射系数按添加量线性估算，3‰ 为参考点。材料光学参数均需实测标定。')
        elif m['kind'] == 'opaque':
            diffuse = [1-value['specular'] for value in rgb]
            fraction = (f'{diffuse[0]:.1%}' if len(set(diffuse)) == 1 else
                        '  '.join(f'{ch} {value:.1%}' for ch, value in zip('RGB', diffuse)))
            self.mat_note.setText(f'漫反射占反射光的 {fraction}。光线在表面反射或被吸收，反射参数待实测。')
        else:
            self.mat_note.setText('此实体保留在三维预览中，仿真时光线直接穿过。')

        if m.get('spectral'):
            self.mat_note.setText(self.mat_note.text() + ' 分色覆盖值优先，可在材料库中修改。')
        if m.get('surfaces'):
            self.mat_note.setText(self.mat_note.text() + f" 已配置 {len(m['surfaces'])} 条表面规则。")

    def pick_part(self, i, *_, keep_page=False):
        if self.loading or not 0 <= i < len(self.parts):
            return
        if self.view.focused_face and self.view.focused_face[0] != i:
            self._clear_receiver_focus()
        self.selection = i
        if keep_page:
            item = self.part_items[i]
            if item.isHidden():
                self.search.clear()
            with C.QSignalBlocker(self.tree):
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
        else:
            self.page_stack.setCurrentIndex(0)
        self.loading = True
        try:
            m = self.project['materials'][i]
            name = self.display_name(i)
            self.part_name.setText(self.part_items[i].text(0))
            self.cad_name.setText(f"{len(self.parts[i]['mesh']):,} 个三角面")
            self.part_name.setToolTip(name)
            size = np.diff(self.parts[i]['bbox'], axis=0)[0]
            self.dimensions.setText(' × '.join(f'{d:.4g}' for d in size) + ' mm')
            self.dimensions.setToolTip('包围盒 X × Y × Z')
            for key in MATERIAL_KEYS:
                self.set_field(key, m[key])
            self.material_details()
            self.view.selected = i
            self.view.update()
        finally:
            self.loading = False

    def new_tree(self):
        self.tree.clear()
        self.part_items = []
        self.search.clear()

        def node(parent, title, sym, ref, weight=False):
            item = W.QTreeWidgetItem(parent, [title, ''])
            item.setIcon(0, icon(sym))
            item.setData(0, Qt.UserRole, ref)
            if weight:
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
            item.setExpanded(True)
            return item

        self.root_item = root = node(self.tree, self.current_name, 'file', 'root', True)
        self.group = node(root, f'装配体  ({len(self.parts)})' if self.parts else '待导入模型', 'cube', 'group', True)
        for i, part in enumerate(self.parts):
            item = node(self.group, self.display_name(i), 'cube', i)
            item.setToolTip(1, '单击切换可见性，仅影响显示')
            self.part_items.append(item)
            self.row_labels(i)
        self.nodes = [
            None,
            node(root, 'RGB 光源', 'light', 'source'),
            node(root, '接收器', 'target', 'detector'),
            node(root, '追迹设置', 'chip', 'solver'),
        ]
        self.result_node = results = node(root, '仿真结果', 'power', 'results', True)
        self.result_items = [
            node(results, title, sym, ref)
            for title, sym, ref in [
                ('接收面分布', 'map', 'heat'),
                ('亮度与照度剖面', 'plot', 'profile'),
                ('方案对比', 'compare', 'compare'),
            ]
        ]
        self.mesh_info.setText(f'{len(self.parts)} 个实体     /     {len(self.view.triangles):,} 个三角面'
                               if self.parts else shortcut_hint('Ctrl+I 导入模型'))

    def row_labels(self, i):
        item = self.part_items[i]
        kind = self.project['materials'][i]['kind']
        item.setIcon(0, icon('cube', {'opaque': '#6f86a1', 'glass': '#087bca', 'ignore': '#b9c2cb'}[kind]))
        item.setIcon(
            1,
            icon('eye' if self.view.visible[i] else 'off', '#7089a4' if self.view.visible[i] else '#acbdcf'),
        )
        item.setForeground(0, G.QColor(INK if self.view.visible[i] else '#8497aa'))
        source = self.project['materials'][i].get('library_name')
        size = ' × '.join(f'{v:.4g}' for v in np.diff(self.parts[i]['bbox'], axis=0)[0])
        item.setToolTip(0, f"{self.display_name(i)}  /  {KINDS[kind]}  /  {len(self.parts[i]['mesh']):,} 个三角面\n{size} mm"
                        + (f'\n来源材料  ·  {source}' if source else ''))

    def filter_parts(self, query):
        if self.loading or not self.project:
            return
        q = query.strip().casefold()
        if q:
            self.group.setExpanded(True)
        for i, item in enumerate(self.part_items):
            material = self.project['materials'][i]
            name = ' '.join([self.display_name(i), KINDS[material['kind']], material.get('library_name', '')])
            item.setHidden(q not in name.casefold())

    def tree_select(self, item, prev):
        if self.loading or not item:
            return
        ref = item.data(0, Qt.UserRole)
        if isinstance(ref, int):
            self.pick_part(ref)
        elif ref in ('source', 'detector', 'solver'):
            self.page_stack.setCurrentIndex(('source', 'detector', 'solver').index(ref) + 1)
        elif ref in ('root', 'group'):
            self.pages.setCurrentIndex(0)
        elif ref == 'results':
            self.show_output(0)
        elif ref in ('heat', 'profile', 'compare'):
            self.pages.setCurrentIndex(('heat', 'profile', 'compare').index(ref) + 1)

    def tree_clicked(self, item, col):
        ref = item.data(0, Qt.UserRole)
        if isinstance(ref, int) and col == 1:
            self.hide_part(ref)
        else:
            self.tree_select(item, None)
            if isinstance(ref, int) or ref in ('source', 'detector', 'solver'):
                if self.right.isHidden():
                    self.toggle_panel(1)

    def tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        if not item or not isinstance(item.data(0, Qt.UserRole), int):
            return
        self.part_menu(item.data(0, Qt.UserRole), -1, self.tree.viewport().mapToGlobal(pos))

    def part_menu(self, i, tri, pos):
        if self.worker is not None or self.loading or not self.project:
            return
        if not self.finish_batch_pick():
            return
        self._cancel_receiver_pick()
        if i < 0:
            # Background clicks keep the current part, never a previous face.
            i, tri = self.selection, -1
        else:
            self.tree.setCurrentItem(self.part_items[i], 0)
        part = self.parts[i]
        m = W.QMenu(self)
        commands = {}

        def add(symbol, text, fn):
            action = m.addAction(icon(symbol), text)
            if fn is None:
                action.setEnabled(False)
            else:
                commands[action] = fn

        title = f'零件 {i}'
        ids = part.get('face_ids')
        if tri >= 0:
            fid = int(ids[tri]) if ids is not None else -1
            title += f'  ·  CAD 面 {fid}' if fid >= 0 else f'  ·  三角片 {tri}'
            self.view.highlight_face(i, np.flatnonzero(ids == fid) if fid >= 0 else [tri])
        name = m.fontMetrics().elidedText(part['name'], Qt.ElideMiddle, 160)
        m.addAction(title + '  ·  ' + name.replace('&', '&&')).setEnabled(False)
        m.addSeparator()
        if tri >= 0:
            if self.project['materials'][i]['kind'] == 'ignore':
                add('target', '面接收器（零件已忽略）', None)
            elif fid < 0:
                add('target', '面接收器（无 CAD 面号）', None)
            else:
                incident = next((j for j, f in enumerate(incident_faces(self.project))
                                 if (f['part'], f['id']) == (i, fid)), None)
                bound = incident is not None or any((f['part'], f['id']) == (i, fid)
                                                    for f in self.project.get('watch_faces', []))
                add('target', '编辑面接收器…' if bound else '设为面接收器…',
                    lambda: self.receiver_selected(i, tri))
                if bound and self.receiver_layer.isEnabled():
                    mode = 'incident' if incident is not None else 'flux'
                    if self.receiver_layer.currentData() == mode:
                        add('map', '关闭结果叠加', lambda: self.receiver_layer.setCurrentIndex(0))
                    else:
                        add('map', '显示入射照度云图' if incident is not None else '显示整面光通量',
                            lambda: self.receiver_layer.setCurrentIndex(self.receiver_layer.findData(mode)))
                    if incident is not None and self._is_surface(incident):
                        add('export', '导出该面照度数据 CSV…', lambda: self.export_result('surface', incident))
                    elif incident is not None:
                        add('map', '查看该面二维照度图', lambda: self.show_receiver(incident, 0))
            add('cube', '编辑该面属性…', lambda: self.face_selected(i, tri))
            if fid >= 0 and self.project['materials'][i]['kind'] != 'ignore':
                add('plot', '曲面自动优化…', lambda: self.optimize_face(i, tri))
            m.addSeparator()
        add('panel', '编辑材料', lambda: self.select_by_view(i))
        add('material', '材料库与分色参数…', self.configure_material)
        if tri < 0:
            add('cube', '表面属性…', self.configure_surfaces)
            if self.view.visible[i] and ids is not None and self.project['materials'][i]['kind'] != 'ignore':
                add('target', '在模型上选接收面…', self._start_receiver_pick)
        m.addSeparator()
        if self.view.visible[i]:
            add('off', '隐藏零件', lambda: self.hide_part(i))
        else:
            add('eye', '显示零件', lambda: self.hide_part(i))
        add('solo', '单独显示', lambda: self.visibility(True))
        add('eye', '显示全部', lambda: self.visibility(False))
        add('fit', '适配窗口', lambda: self.orient('fit'))
        try:
            command = commands.get(m.exec_(pos))
        finally:
            self.view.clear_face()
            m.deleteLater()
        if command is not None:
            command()

    def hide_part(self, i):
        self._clear_receiver_focus()
        self.view.visible[i] = not self.view.visible[i]
        self.row_labels(i)
        self.view.update()

    def visibility(self, solo):
        if not self.project:
            return
        self._clear_receiver_focus()
        for i in range(len(self.parts)):
            self.view.visible[i] = not solo or i == self.selection
            self.row_labels(i)
        self.pages.setCurrentIndex(0)
        self.view.update()

    def select_by_view(self, i):
        if self.worker is None and 0 <= i < len(self.parts):
            self.selection = i
            self.show_properties(0)

    def show_properties(self, index):
        if self.worker or not self.project or (index == 0 and not self.parts):
            return
        if self.right.isHidden():
            self.toggle_panel(1)
        item = self.nodes[index] if index else self.part_items[self.selection]
        if item.isHidden():
            self.search.clear()
        self.tree.setCurrentItem(item, 0)
        self.tree.scrollToItem(item)
        self.page_stack.setCurrentIndex(index)
        if not index:
            self.pick_part(self.selection)

    def help_dialog(self):
        d = W.QDialog(self)
        d.setWindowTitle('RayLab   ·   操作指南')
        v = W.QVBoxLayout(d)
        v.setContentsMargins(22, 19, 22, 20)
        v.setSpacing(11)
        v.addWidget(label('工程操作与快捷键', 17, INK, 600))
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        content, tips = panel(space=10)
        scroll.setWidget(content)
        v.addWidget(scroll, 1)
        for title, info in [
            ('Ctrl + N', '新建空白工程，或选择可直接仿真的透光平板、45° 反射镜模板。'),
            ('Ctrl + O / I', '打开工程或导入模型。可拖入 .raylab、JSON、STEP、STP 或 NPZ 文件。'),
            ('Ctrl + S', '新工程默认保存为 .raylab，包含网格和外部数据。已有工程按原格式保存。'),
            ('Ctrl + Shift + S', '另存为 .raylab 或 JSON。迁移 JSON 时请一同复制引用的文件。'),
            ('工程树', '选中零件编辑材料，单击眼睛切换显示，右键可单独显示。'),
            ('三维模型', '左键拖动旋转，右键单击打开菜单，右键拖动平移，滚轮缩放。按 F 适配窗口。'),
            ('视角', '单击方向立方体切换朝向，比例保持不变。单击小房子恢复初始视图。'),
            ('面接收器', '右键单击实体面并选择“设为面接收器”，或在接收器面板中选面。Esc 取消选面。'),
            ('连续选面', '接收器 → 连续选面，逐个单击，重复单击移除。勾选测量项后统一应用，Esc 取消。'),
            ('结果叠加', '双击照度行查看二维图或单独查看三维表面。单面查看时可直接导出该面 CSV，Esc 返回装配。'),
            ('Shift + 单击', '选取真实几何面，编辑粗糙度、涂层或反射角分布。虚拟剖面不可赋值。'),
            ('Ctrl + M', '打开材料库。可独立管理和导入导出 JSON、CSV，也可给选中零件应用材料。'),
            ('工程工具', '光源阵列设置各灯，观察设置可启用有限入瞳。'),
            ('样片拟合', '选中透光实体，输入实测平板数据。固定折射率与散射方向参数。'),
            ('扫描与收敛', '按最低平均亮度筛选均光方案，应用后用独立批次复核采样误差。'),
            ('曲面自动优化', '右键选择 CAD 平面，可按壁厚和间距自动避让结构，也可描点或导入 DXF、CSV、TXT。'),
            ('剖切与光路', '仅改变视图。若要排除实体，请将材料交互类型改为“忽略”。'),
            ('方案对比', '固定当前结果后修改参数，再次求解可对比变化。固定结果限本次会话。'),
            ('Ctrl + 1 / 2 / 3 / 4', '三维模型、接收面、分布剖面、方案对比'),
            ('Ctrl + Shift + D', '设置 CPU 线程上限，按 ⌘R 重新求解。' if MACOS else
             '计算设备。设置单张显卡或 CPU 线程上限，按 F5 使用新设置。'),
            ('光学校核', 'Ctrl+Shift+I 设置介质与界面，Ctrl+Shift+F5 合并三批，Ctrl+Shift+L 对标照度。'),
            ('⌘Z / ⇧⌘Z' if MACOS else 'Ctrl + Z / Y', '撤销或重做参数修改'),
            ('⌘R / F5' if MACOS else 'F5', '运行仿真。上次结果在重算前保留，参数不一致时禁止导出。'),
            ('Esc', '仿真中停止追迹。自动收敛只合并已完成的批次，固定光线数和复核保留上次结果。'),
            ('F6 / F7 / F8', '切换工程树、属性编辑器、输出面板'),
            ('F11', '切换专注视图'),
            ('Ctrl + Shift + 0', '恢复默认布局'),
        ]:
            h = row(12)
            a = label(shortcut_hint(title), 13, BLUE, 600)
            a.setFixedWidth(136)
            h.addWidget(a)
            text = label(shortcut_hint(info), 13, INK)
            text.setWordWrap(True)
            h.addWidget(text, 1)
            tips.addLayout(h)
        tips.addStretch()
        screen = self.screen().availableGeometry()
        d.resize(min(800, screen.width() - 40), min(770, screen.height() - 80))
        v.addWidget(make_button('关闭', d.accept, kind='sub'), 0, Qt.AlignRight)
        d.exec_()

    def load_fields(self):
        # A face is bound by the project, never inferred from the selected material.
        combo = self.fields['roi_mode']
        idx = combo.findData('face')
        sight = (self.project.get('roi_face') or {}).get('sight', {})
        with C.QSignalBlocker(self.sight_toggle), C.QSignalBlocker(self.sight_plane):
            self.sight_toggle.setChecked(sight.get('enabled', False))
            reference = self.project['detector']['XYZ'.index(self.project['axis'][1])]
            spec = self.project.get('roi_face') or {}
            if 'plane' not in sight and 'part' in spec and self.parts and 0 <= spec['part'] < len(self.parts):
                target = self.parts[spec['part']]
                if 'face_ids' in target:
                    tri = target['mesh'][target['face_ids'] == spec.get('id')]
                    if len(tri):
                        reference = float(tri[0, 0, 'XYZ'.index(self.project['axis'][1])])
            self.sight_plane.setValue(sight.get('plane', reference))
        if isinstance(self.project.get('roi_face'), dict):
            from assembly import face_label
            if idx < 0:
                combo.addItem('CAD 面投影', 'face')
                idx = combo.findData('face')
            spec = self.project['roi_face']
            text = face_label(self.project) if 'part' in spec and 'id' in spec else 'CAD 面投影'
            combo.setItemText(idx, f"CAD 面 {spec.get('id', '')}")
            combo.setItemData(idx, text, Qt.ToolTipRole)
        elif idx >= 0:
            combo.removeItem(idx)
        for key in self.fields:
            if key in adaptive.DEFAULTS:
                self.set_field(key, self.project.get(key, adaptive.DEFAULTS[key]))
            elif key not in MATERIAL_KEYS:
                val = self.project[key[:-1]][int(key[-1])] if key[-1].isdigit() else self.project[key]
                self.set_field(key, val)
        for i, mcd in enumerate(self.project['mcd']):
            if mcd > 0:
                self.previous_mcd[i] = mcd
        self.source_details()
        self._check_screen()

    def history(self, delta):
        if self.worker or not self.project:
            return
        self.commit()
        src, dst = (self.undo_stack, self.redo_stack) if delta < 0 else (self.redo_stack, self.undo_stack)
        if not src:
            return
        dst.append(deepcopy(self.project))
        self.project = src.pop()
        self.snapshot = deepcopy(self.project)
        self.reload_edit()

    def reload_edit(self):
        self.loading = True
        page = self.page_stack.currentIndex()
        try:
            self.load_fields()
            if self.parts:
                self.view.materials(self.project['materials'])
            for i in range(len(self.parts)):
                self.row_labels(i)
        finally:
            self.loading = False
        self.pick_part(self.selection)
        self.page_stack.setCurrentIndex(page)
        self.filter_parts(self.search.text())
        self.refresh()

    def edit_optics(self, purpose, triangle=None, part=None):
        if self.worker is not None:
            return
        if purpose != 'material' and (not self.project or (not self.parts and purpose not in ('sources', 'camera'))):
            return
        self.commit()
        cfg = deepcopy(self.project)
        i = self.selection if part is None else part
        d = None
        try:
            if purpose == 'material':
                from materials_dialog import MaterialDialog

                d = MaterialDialog(cfg, i if self.parts else None, self)
            elif purpose == 'surface':
                from materials_dialog import SurfaceDialog

                d = SurfaceDialog(cfg, self.parts, i, triangle_index=triangle, parent=self)
            elif purpose == 'face_receiver':
                from transport_dialog import FaceReceiverDialog

                try:
                    d = FaceReceiverDialog(cfg, self.parts, i, triangle, parent=self)
                except ValueError as exc:
                    W.QMessageBox.information(self, '无法设置面接收器', str(exc))
                    return
                self.view.highlight_face(i, d.indices)
                # Keep the picked face visible alongside the settings.
                d.adjustSize()
                bounds = self.frameGeometry().intersected(self.screen().availableGeometry())
                if bounds.width() > d.width()+48 and bounds.height() > d.height()+48:
                    x = (bounds.right()-d.width()-16 if G.QCursor.pos().x() < bounds.center().x()
                         else bounds.left()+16)
                    d.move(x, bounds.center().y()-d.height()//2)
            elif purpose == 'sources':
                from source_dialog import SourceDialog

                d = SourceDialog(cfg, self)
            elif purpose == 'transport':
                from transport_dialog import TransportDialog
                d = TransportDialog(cfg, self.parts, parent=self)
            elif purpose == 'camera':
                from camera_dialog import CameraDialog

                d = CameraDialog(cfg, self)
            elif purpose == 'fit':
                if cfg['materials'][i]['kind'] != 'glass':
                    W.QMessageBox.information(self, '样片拟合', '请在工程树中选中透光介质。')
                    return
                from fit_dialog import FitDialog

                d = FitDialog(cfg, i, parent=self)
            elif purpose in ('scan', 'convergence'):
                from assembly import validate
                from study_dialog import StudyDialog

                validate(cfg, self.parts)
                d = StudyDialog(cfg, parent=self, mode=purpose)
            else:
                raise ValueError('未知的工程工具')
            if d.exec_() != W.QDialog.Accepted:
                return
            if purpose == 'material' and not self.parts:
                return
            if purpose in ('transport', 'face_receiver'):
                cfg=d.values()
            elif purpose in ('material', 'fit'):
                cfg['materials'][i] = d.values()
            elif purpose == 'surface':
                rules = d.values()
                if rules:
                    cfg['materials'][i]['surfaces'] = rules
                else:
                    cfg['materials'][i].pop('surfaces', None)
            elif purpose in ('scan', 'convergence'):
                if d.selected_project is None:
                    return
                cfg = deepcopy(d.selected_project)
            else:
                cfg.update(d.values())
            if self.project != cfg:
                old = self.project
                self.project = cfg
                try:
                    self.reload_edit()
                except Exception:
                    self.project = old
                    self.reload_edit()
                    raise
                self.append_log(d.windowTitle() + '    参数已应用' + (f'，{RUN_HINT} 重新求解' if self.parts else ''))
                if purpose == 'material':
                    self.show_properties(0)
                    self.status.setText(f'已更新零件材料，按 {RUN_HINT} 重新仿真')
                if purpose == 'face_receiver':
                    # Keep the actual target selected in the tree while showing its receivers.
                    if self.right.isHidden():
                        self.toggle_panel(1)
                    self.page_stack.setCurrentIndex(2)
                    self.status.setText(f"已更新零件 {i} · CAD 面 {d.spec['id']}，按 {RUN_HINT} 重新仿真后查看接收器明细")
        except Exception as e:
            self.error('无法应用光学设置', str(e), traceback.format_exc())
        finally:
            if d is not None:
                d.deleteLater()
            if purpose in ('surface', 'face_receiver'):
                self.view.clear_face()

    def configure_material(self):
        self.edit_optics('material')

    def configure_surfaces(self):
        self.edit_optics('surface')

    def face_selected(self, i, tri):
        if self.worker is None and 0 <= i < len(self.parts):
            self.select_by_view(i)
            self.edit_optics('surface', tri)

    def _start_receiver_pick(self):
        if not self.finish_batch_pick():
            return
        self._cancel_receiver_pick()
        self.show_properties(2)
        self.pick_receiver.setChecked(True)

    def _cancel_receiver_pick(self):
        self.pick_receiver.setChecked(False)
        self.batch_pick.setChecked(False)

    def _receiver_page_changed(self):
        # Pause a batch while inspecting another panel. Its faces are still
        # pending until explicitly applied or cancelled.
        if self.batch_pick.isChecked():
            active = self.pages.currentIndex() == 0 and self.page_stack.currentIndex() == 2
            self.view.set_receiver_mode(active)
            self.cancel_pick.setEnabled(active)
            if active:
                self._clear_receiver_focus()
                self._show_batch_faces()
            else:
                self.view.clear_face()
                self.view_settings()
        else:
            self.pick_receiver.setChecked(False)

    def _receiver_mode(self, enabled):
        if enabled:
            self.pages.setCurrentIndex(0)
            self._clear_receiver_focus()
        else:
            self.picking_optimization = False
        self.batch_pick.setVisible(not enabled)
        self.pick_receiver.setText('取消选面    Esc' if enabled else '在三维模型上选面')
        self.cancel_pick.setEnabled(enabled)
        self.view.set_receiver_mode(enabled)
        self.view_settings()

    def _batch_mode(self, enabled):
        self.pick_receiver.setVisible(not enabled)
        self.receiver_note.setVisible(not enabled)
        self.batch_box.setVisible(enabled)
        self.batch_apply.setVisible(enabled)
        self.batch_pick.setText('取消选面  Esc' if enabled else '连续选面')
        if enabled:
            self.pages.setCurrentIndex(0)
            self._receiver_page_changed()
        else:
            self.batch_faces.clear()
            self.view.clear_face()
            self.view.set_receiver_mode(False)
            self.cancel_pick.setEnabled(False)
            self.view_settings()

    def _batch_summary(self):
        keys = list(self.batch_faces)
        self.batch_summary.setToolTip('\n'.join(f'零件 {i} · 面 {fid}' for i, fid in keys))
        groups = {}
        for i, fid in keys[-8:]:
            groups.setdefault(i, []).append(str(fid))
        lines = [f"零件 {i} · 面 {'、'.join(ids)}" for i, ids in groups.items()]
        if len(keys) > 8:
            lines.insert(0, f'另有 {len(keys)-8} 面，悬停查看全部')
        self.batch_summary.setText('\n'.join(lines) or '单击模型上的面，再次单击可移除。')
        measurement = self.batch_incident.isChecked() or self.batch_flux.isChecked()
        self.batch_warning.setText('请至少选择一项测量。')
        self.batch_warning.setVisible(not measurement)
        self.batch_back.setEnabled(bool(keys))
        self.batch_apply.setEnabled(bool(keys) and measurement)
        self.batch_apply.setText(f'应用所选 ({len(keys)})')

    def _show_batch_faces(self):
        self.view.highlight_faces((i, ids) for (i, _), ids in self.batch_faces.items())
        self._batch_summary()
        self.view_settings()

    def _batch_back(self):
        if self.batch_faces:
            self.batch_faces.popitem()
            if self.batch_faces:
                self.pick_part(next(reversed(self.batch_faces))[0], keep_page=True)
            self._show_batch_faces()

    def _toggle_batch_face(self, i, tri):
        from transport_dialog import picked_face
        try:
            spec, indices = picked_face(self.project, self.parts, i, tri)
        except ValueError as exc:
            self.batch_warning.setText(str(exc))
            self.batch_warning.show()
            return
        key = spec['part'], spec['id']
        if key in self.batch_faces:
            del self.batch_faces[key]
        else:
            self.batch_faces[key] = indices
        self.pick_part(i, keep_page=True)
        self._show_batch_faces()

    def _confirm_batch_move(self, conflict):
        prompt = W.QMessageBox(W.QMessageBox.Question, '接收面与主屏冲突', conflict.message, parent=self)
        prompt.setDetailedText(conflict.details)
        move = prompt.addButton('外移主屏并应用', W.QMessageBox.AcceptRole)
        prompt.setDefaultButton(prompt.addButton('返回选面', W.QMessageBox.RejectRole))
        prompt.exec_()
        accepted = prompt.clickedButton() is move
        prompt.deleteLater()
        return accepted

    def _apply_batch(self):
        from transport_config import check_transport, screen_conflict, set_incident_faces, watch_name
        if self.worker or not self.batch_faces or not self.batch_apply.isEnabled():
            return False
        self.commit()
        cfg = deepcopy(self.project)
        maps = incident_faces(cfg)
        watched = cfg.get('watch_faces', [])
        existing_maps = {(f['part'], f['id']) for f in maps}
        existing_flux = {(f['part'], f['id']) for f in watched}
        used = {f['name'] for f in watched}
        used.add((cfg.get('aux_screen') or {}).get('name'))
        for i, fid in self.batch_faces:
            if self.batch_incident.isChecked() and (i, fid) not in existing_maps:
                maps.append(dict(part=i, id=fid))
            if self.batch_flux.isChecked() and (i, fid) not in existing_flux:
                name = watch_name(i, fid, used)
                used.add(name)
                watched.append(dict(part=i, id=fid, name=name))
        if len(maps) > len(existing_maps):
            set_incident_faces(cfg, maps)
        if len(watched) > len(existing_flux):
            cfg['watch_faces'] = watched
        try:
            conflict = screen_conflict(cfg, self.parts, maps)
            if conflict:
                if not self._confirm_batch_move(conflict):
                    return False
                move_screen_outside(cfg, conflict)
            check_transport(cfg, self.parts)
        except ValueError as exc:
            self.batch_warning.setText(str(exc))
            self.batch_warning.show()
            return False
        count = len(self.batch_faces)
        last_part = next(reversed(self.batch_faces))[0]
        self._cancel_receiver_pick()
        self.pick_part(last_part, keep_page=True)
        if self.project == cfg:
            self.status.setText(f'所选 {count} 面已有相应测量，未重复添加')
            return True
        self.project = cfg
        self.reload_edit()
        message = (f"已应用 {count} 面，新增照度 {len(maps)-len(existing_maps)} 面、"
                   f"光通量 {len(watched)-len(existing_flux)} 面，按 {RUN_HINT} 重算")
        self.status.setText(message)
        self.append_log(message)
        return True

    def finish_batch_pick(self):
        if not self.batch_faces:
            return True
        prompt = W.QMessageBox(W.QMessageBox.Question, '连续选面',
                                f'有 {len(self.batch_faces)} 个待应用的接收面，如何处理？', parent=self)
        apply = prompt.addButton('应用所选', W.QMessageBox.AcceptRole)
        apply.setEnabled(self.batch_apply.isEnabled())
        discard = prompt.addButton('放弃所选', W.QMessageBox.DestructiveRole)
        prompt.setDefaultButton(prompt.addButton('继续选面', W.QMessageBox.RejectRole))
        prompt.exec_()
        choice = prompt.clickedButton()
        prompt.deleteLater()
        if choice is discard:
            self._cancel_receiver_pick()
            return True
        self.show_properties(2)
        self.pages.setCurrentIndex(0)
        return choice is apply and self._apply_batch()

    def receiver_selected(self, i, tri):
        if self.worker is not None or not 0 <= i < len(self.parts):
            return
        if self.batch_pick.isChecked():
            self._toggle_batch_face(i, tri)
            return
        optimize = self.picking_optimization
        self._cancel_receiver_pick()
        if optimize:
            self.optimize_face(i, tri)
        else:
            self.pick_part(i, keep_page=True)
            self.edit_optics('face_receiver', tri, part=i)

    def start_optimization_pick(self):
        if not self.finish_batch_pick():
            return
        self._cancel_receiver_pick()
        self.picking_optimization = True
        self.pick_receiver.setChecked(True)

    def optimize_face(self, index, triangle):
        if self.worker is not None or not self.project:
            return
        self.commit()
        ids = self.parts[index].get('face_ids')
        if ids is None or triangle < 0 or ids[triangle] < 0:
            self.error('无法优化', '请选择带 CAD 面号的平面。')
            return
        try:
            from plane_dialog import PlaneDialog
            dialog = PlaneDialog(self.project, self.parts, index, int(ids[triangle]), self)
            try:
                dialog.exec_()
                path = dialog.open_path
            finally:
                dialog.deleteLater()
            if path and self.confirm():
                self.launch('open', path=path)
        except Exception as exc:
            self.error('无法优化所选面', str(exc), traceback.format_exc())

    def transport_setup(self):
        self.edit_optics('transport')

    def replicate(self):
        if self.worker is not None or not self.project or not self.finish_batch_pick():
            return
        self.commit()
        if not self._screen_ready():
            return
        cfg=self.project
        try:
            seeds=adaptive.replicate_seeds(cfg)
        except ValueError as exc:
            self.error('无法安排复核批次', str(exc))
            return
        # Follow the batch size shown in the active tracing mode.
        self.launch('simulate',cfg,seeds=seeds)

    def lighttools(self):
        if not self.project or self.worker is not None:
            return
        self.commit()
        valid=self.project==self.cfg and not self.edit_pending
        from lt_dialog import LTDialog
        dialog=LTDialog(self.project,self.result if valid else None,parent=self)
        try:
            if dialog.exec_()==W.QDialog.Accepted:
                binding=dialog.values()
                # The reference is external metadata. Changing it does not
                # invalidate transport if optical parameters are unchanged.
                for q in ([self.project,self.cfg] if valid else [self.project]):
                    if binding:
                        q['lt_reference']=deepcopy(binding)
                    else:
                        q.pop('lt_reference',None)
                self.refresh()
                self.append_log('LightTools 对标    '+binding.get('receiver','已清除引用'))
        finally:
            dialog.deleteLater()

    def _is_surface(self, index):
        surfaces = self.result.get('incident_surfaces') if self.result else None
        return bool(surfaces and surfaces[index] is not None)

    def _clear_receiver_focus(self):
        if self.view.focused_face is None:
            return
        self.view.leave_receiver()
        self._focused_surface = None
        self.exit_face.hide()
        self.exit_face_key.setEnabled(False)
        self._export_labels()
        self.view_settings()

    def _export_labels(self):
        # The 2D selector may still point to an unrelated plane in the background.
        title = self.map_mode.currentText()
        face = self.view.focused_face
        self.image_action.setText(f'二维分布图 · {title} · PNG')
        self.profile_action.setText(f'二维剖面 · {title} · CSV')
        self.image_action.setEnabled(face is None)
        self.profile_action.setEnabled(face is None)
        self.matrix_action.setEnabled(face is None or self._focused_surface is not None)
        if face is None:
            self.matrix_action.setText(f'二维矩阵 · {title} · CSV')
        elif self._focused_surface is not None:
            self.matrix_action.setText('当前表面照度 · 零件 %d · 面 %d · CSV' % face)
        else:
            self.matrix_action.setText('整面通量见仿真统计 JSON')

    def show_receiver(self, i, col):
        item = self.receivers.item(i, 0)
        mode = item.data(Qt.UserRole) if item else None
        if not mode or not self.result or self.worker or self.cfg != self.project or self.edit_pending:
            return
        if not self.finish_batch_pick() or self.cfg != self.project:
            return
        self._cancel_receiver_pick()
        index = incident_index(mode)
        watch = item.data(Qt.UserRole + 1)
        if index is not None:
            face = self.result['incident_results'][index]
        else:
            face = watch
        if face:
            self.pick_part(face['part'], keep_page=True)
        if watch or (index is not None and self._is_surface(index)):
            self.pages.setCurrentIndex(0)
            layer = ('absorbed' if col == 3 else 'flux') if watch else 'incident'
            self.receiver_layer.setCurrentIndex(self.receiver_layer.findData(layer))
            self.view.focus_receiver(face['part'], face['id'])
            self._focused_surface = index
            self.exit_face.show()
            self.exit_face_key.setEnabled(True)
            self._export_labels()
            self.view_settings()
        else:
            self._clear_receiver_focus()
            self.map_mode.setCurrentIndex(self.map_mode.findData(mode))
            self.pages.setCurrentIndex(1)

    def _sync_incident_maps(self, preserve):
        """Keep the same physical face selected when rows are removed or reordered."""
        faces = incident_faces(self.cfg) if self.result else []
        planar = [j for j in range(len(faces)) if not self._is_surface(j)]
        selected = self.map_mode.currentData()
        old = incident_index(selected)
        if not preserve or not self._map_faces or old is not None:
            face = self._map_faces[old] if old is not None and old < len(self._map_faces) else None
            keep = faces.index(face) if face in faces else None
            selected = incident_mode(keep if keep in planar else planar[0]) if planar else 'luminance'
        self._map_faces = faces
        for combo in (self.map_mode, self.profile_mode):
            with C.QSignalBlocker(combo):
                combo.clear()
                for key, label_text in MAPS.items():
                    if key != 'incident' or not planar:
                        if key == 'incident' and faces:
                            label_text = '表面照度见三维模型'
                        combo.addItem(label_text, key)
                        if key == 'incident':
                            combo.model().item(combo.count()-1).setEnabled(False)
                    else:
                        for j in planar:
                            face = faces[j]
                            name = f"照度 {face['part']} · 面 {face['id']}"
                            combo.addItem(name, incident_mode(j))
                combo.setCurrentIndex(combo.findData(selected))

    def fill_receivers(self):
        table = self.receivers
        table.setRowCount(0)
        self.surface_export.clear()
        self.surface_export.menuAction().setVisible(False)
        r = self.result
        if not r:
            return

        def add(name, kind, total, absorbed=None, stats=None, mode=None, watch=None, tip=''):
            i = table.rowCount()
            table.insertRow(i)
            if stats:
                unit = 'cd/m²' if mode == 'luminance' else 'lx'
                tip += (f"\nP10 {stats['p10']:,.5g} {unit}    P90 {stats['p90']:,.5g} {unit}"
                        f"    非零面元 {stats['nonzero_tiles']:,} / {stats['tiles']:,}")
                if not stats['uniformity_valid']:
                    tip += '\nP90 为零，无法计算均匀度。请核对暗区、增加光线数或降低分辨率。'
            values = [name, kind, f'{total:.7g}', f'{absorbed:.7g}' if absorbed is not None else '—',
                      uniformity_text(stats), watch['name'] if watch else '—']
            for j, value in enumerate(values):
                cell = W.QTableWidgetItem(value)
                if j == 0:
                    cell.setData(Qt.UserRole, mode)
                    cell.setData(Qt.UserRole + 1, watch)
                if tip:
                    cell.setToolTip(tip.strip())
                if j == 4 and stats and not stats['uniformity_valid']:
                    cell.setForeground(G.QColor(GOLD))
                table.setItem(i, j, cell)

        for j, f in enumerate(r.get('incident_results', [])):
            name = f"零件 {f['part']} · 面 {f['id']}"
            surface = self._is_surface(j)
            stats = f['metrics_lx']
            if surface:
                self.surface_export.menuAction().setVisible(True)
                self.surface_export.addAction(name, lambda _=False, k=j: self.export_result('surface', k))
                tip = (f"{name}    {f['area_mm2']:.5g} mm²\n整面平均 {stats['mean']:,.5g} lx"
                       f"    峰值 {stats['peak']:,.5g} lx\n按面积加权，含双向、多次入射。双击单面查看。")
            else:
                tip = f"{name}    沿 {self.cfg['axis']} 正向投影，双击查看二维图。"
            add(name, '表面照度 · 双向' if surface else '入射照度', f['flux_lm'],
                stats=stats, mode=incident_mode(j), tip=tip)
        add('主出射屏', '出射屏照度', r['captured'], stats=r.get('exit_metrics'), mode='total')
        add('观察视锥 / 入瞳', '亮度', r['cone_flux'], stats=r['metrics'], mode='luminance')
        watched = {f['name']: f for f in self.cfg.get('watch_faces', [])}
        table.setColumnHidden(5, not watched)
        for name, flux in r.get('receiver_flux', {}).items():
            face = watched.get(name)
            if face:
                target = f"零件 {face['part']} · 面 {face['id']}"
                add(target, '界面双向入射', flux, r['receiver_absorbed'].get(name),
                    mode='watch', watch=face, tip=f'{target}    监测名称  {name}\n双击查看光通量，双击吸收列查看吸收量。')
            else:
                add(name, '辅助屏 · 空气传播', flux)

    def configure_sources(self):
        self.edit_optics('sources')

    def configure_camera(self):
        self.edit_optics('camera')

    def fit_sample(self):
        self.edit_optics('fit')

    def study(self, mode):
        self.edit_optics(mode)

    def budget(self):
        from camera_dialog import audit

        audit(self)

    def _report_scene(self):
        """Identify packaged inputs in reports without exposing temporary paths."""
        if not self.project_path or self.project_path.suffix.lower() != '.raylab':
            return self.cfg
        _, members = bundle_document(self.saved)
        scene = deepcopy(self.cfg)
        for node, key in project_files(scene):
            name = members.get(Path(node[key]))
            if name:
                node[key] = f'{self.project_path.name}!/{name}'
        return scene

    def reference(self):
        if self.result is None or self.cfg != self.project or self.worker:
            return
        try:
            from reference_dialog import ReferenceDialog

            d = ReferenceDialog(self._report_scene(), self.result, parent=self)
            d.exec_()
            d.deleteLater()
        except Exception as exc:
            self.error('无法打开参考对标', str(exc), traceback.format_exc())

    def assign(self, job):
        self._clear_receiver_focus()
        self.file_notice.hide()
        preserve = (
            job.task == 'simulate' and self.project is not None and self.project['cache'] == job.cfg['cache']
        )
        old_selection = self.selection
        old_page = self.page_stack.currentIndex()
        attaching = job.task == 'import' and is_draft(self.project)
        self.loading = True
        try:
            self.project = deepcopy(job.cfg)
            self.cfg = deepcopy(job.cfg) if job.result is not None else None
            self.result = job.result
            # A new solve can have identical controls but different data.
            self._heat_key = self._profile_key = self.map_ax = None
            self.parts = job.parts
            if not preserve:
                if not attaching:
                    if self.bundle_dir:
                        self.bundle_dir.cleanup()
                    self.bundle_dir = getattr(job, 'bundle_dir', None)
                    self.saved = deepcopy(job.cfg)
                    recipe = getattr(job, 'recipe_path', None)
                    self.recipe_path = Path(recipe).resolve() if recipe else None
                    self.project_path = Path(job.path) if job.task == 'open' and not recipe else None
                    self.file_hardware = getattr(job, 'hardware', {})
                    self.file_stamp = getattr(job, 'file_stamp', None)
                    self.template = getattr(job, 'template', None) if self.parts else None
                    if recipe:
                        self.current_name = self.recipe_path.stem + '_工程'
                    elif job.task == 'new':
                        self.current_name = job.name
                    else:
                        self.current_name = Path(job.path).stem if job.path else '装配工程'
                if job.path:
                    self.last_directory = Path(getattr(job, 'recipe_path', job.path)).parent
                self.previous_mcd = [1.0] * 3
                self.undo_stack.clear()
                self.redo_stack.clear()
                self.slider.setValue(500)
                self.cut.setCurrentIndex(self.cut.findData(-1))
                self.pages.setCurrentIndex(0)
                self.out_tabs.setCurrentIndex(0)
                self.start_page.set_draft(not self.parts)
                self.start_page.setVisible(not self.parts)
                self.view.setVisible(bool(self.parts))
                self.view_tools.setVisible(bool(self.parts))
            self.snapshot = deepcopy(self.project)
            self.view.model(self.cfg or self.project, self.parts, self.result)
            self._prepare_receiver_layers(preserve)
            self.view_settings()
            if not preserve:
                self.new_tree()
            self.load_fields()
            best = next((i for i, m in enumerate(self.project['materials']) if m['kind'] == 'glass'), 0)
            idx = old_selection if preserve else best
            if not self.parts:
                self.selection = -1
                self.tree.setCurrentItem(self.nodes[1])
                self.page_stack.setCurrentIndex(1)
            elif not preserve:
                self.tree.setCurrentItem(self.part_items[idx])
        finally:
            self.loading = False
        self.pick_part(idx)
        if preserve:
            self.page_stack.setCurrentIndex(old_page)
        self.compare_dirty = True
        self.comparison.set_current(self.cfg, self.result, self.current_name)
        self.preview.set_result(self.cfg, self.result)
        self.spark.set_result(self.cfg, self.result)
        self.fill_receivers()
        self._sync_incident_maps(preserve)
        self._export_labels()
        self.absorbed.setRowCount(0)
        if self.result is not None:
            self.show_results()
            self.absorbed.setRowCount(len(self.parts))
            for i, lm in enumerate(self.result['part_absorbed']):
                values = [
                    self.part_items[i].text(0),
                    KINDS[self.cfg['materials'][i]['kind']],
                    f'{lm:.6g}',
                    f"{lm/self.result['emitted']:.3%}",
                    *[f'{self.result[k][i]:.6g}' if k in self.result else '—'
                      for k in ('part_incident','part_reflected','part_transmitted','part_surface_absorbed','part_unresolved')],
                ]
                for j, value in enumerate(values):
                    cell = W.QTableWidgetItem(value)
                    cell.setTextAlignment(Qt.AlignVCenter | (Qt.AlignCenter if j >= 2 else Qt.AlignLeft))
                    self.absorbed.setItem(i, j, cell)
            self.append_log(self.current_name + '    ' + self.status.text())
            self.append_log(self.result['backend'] + '    光通量守恒核对通过')
            if self.result.get('backend_note'):
                self.append_log('设备切换记录    '+self.result['backend_note'])
            if self.result.get('warning'):
                self.append_log(self.result['warning'])
        else:
            self.clear_results()
            self.append_log(self.current_name + '    ' + self.status.text())

    def _file_feedback(self, message, tooltip=''):
        self.file_notice.setText(message)
        self.file_notice.setToolTip(tooltip)
        self.file_notice.show()
        self.notice_timer.start(4000)

    def _show_stale(self, stale):
        for widget in (self.metrics_stale, self.preview_stale, self.stale_note):
            widget.setVisible(stale)
        if stale:
            self.stale_note.setText(
                f"上次结果  ·  {self.result['total_rays']:,} 条光线    参数已更改，请按 {RUN_HINT} 重新仿真")
        self.out_tabs.setTabText(0, '上次结果' if stale else '结果摘要')
        self.out_tabs.setTabText(3, '接收器 · 上次' if stale else '接收器')

    def mark(self, message, color=GREEN, tooltip=''):
        self.badge.setText(message)
        fg = {GREY: '#d1e0f0', GOLD: '#ffd18c', BLUE: '#97ccff'}.get(color, '#87e6c8')
        self.badge.setStyleSheet(f'font-size:12px; color:{fg}')
        self.badge.setToolTip(tooltip)

    def gate(self, valid):
        for b in (
            self.export,
            self.export_menu.menuAction(),
            self.export_image,
            self.export_profile,
            self.pin,
            self.pin_action,
            self.budget_button,
            self.audit_action,
            self.reference_button,
            self.reference_action,
        ):
            b.setEnabled(valid)

    def busy(self, yes):
        if yes:
            self._cancel_receiver_pick()
        for action in self.idle_actions:
            action.setEnabled(not yes)
        for action in self.document_actions + [self.tree, self.page_stack]:
            action.setEnabled(not yes and self.project is not None)
        for action in self.actions + [self.run_button, self.search]:
            action.setEnabled(not yes and bool(self.parts))
        if yes or self.project is None:
            self.gate(False)
            for b in [self.undo_btn, self.redo_btn, self.undo_action, self.redo_action]:
                b.setEnabled(False)

    def refresh(self):
        if self.loading or self.worker is not None or not self.project:
            return
        self.edit_pending = False
        if self.project != self.snapshot:
            self.undo_stack.append(self.snapshot)
            self.undo_stack = self.undo_stack[-100:]
            self.redo_stack.clear()
            self.snapshot = deepcopy(self.project)
        for pair, stack in [
            ((self.undo_action, self.undo_btn), self.undo_stack),
            ((self.redo_action, self.redo_btn), self.redo_stack),
        ]:
            for w in pair:
                w.setEnabled(bool(stack))
        dirty = self.has_unsaved_changes()
        fname = self.project_path.name if self.project_path else self.current_name
        self.doc.setText(
            self.doc.fontMetrics().elidedText(
                ('* ' if dirty else '') + fname, Qt.ElideMiddle, self.doc.maximumWidth()
            )
        )
        self.doc.setToolTip(str(self.project_path or self.current_name))
        self.root_item.setText(0, self.project_path.stem if self.project_path else fname)
        self.setWindowTitle(('* ' if dirty else '') + fname + '   —   RayLab   ·   非序列光学仿真')
        valid = self.result is not None and self.project == self.cfg
        self.gate(valid)
        self.history_export.setEnabled(bool(valid and self.result.get('convergence')))
        self.compare_dirty = True
        if self.pages.currentIndex() == 3:
            self.sync_compare()
        self.view.cfg = self.project
        self.view_settings()
        if not self.parts:
            self.mark('空白工程  ·  待导入模型', GREY)
        elif not self.result:
            self.mark(f'等待运行  ·  {RUN_HINT}', GREY)
        elif not valid:
            self.mark('参数已改  ·  图表为上次结果', GOLD)
        elif self.result.get('warning'):
            self.mark('仿真提示  ·  查看日志', GOLD, self.result['warning'])
        else:
            self.mark('●  结果已更新')
        self.result_node.setText(
            0, '仿真结果' if valid else '上次结果' if self.result else '仿真结果  (待计算)'
        )
        self._show_stale(self.result is not None and not valid)
        self.export.setToolTip(
            '导出当前工程的分布图、剖面、矩阵或统计' if valid else '请先运行当前参数，再导出结果'
        )

    def stage(self, msg):
        if self.worker and self.worker.stop_requested.is_set():
            return
        self.device.setText(msg)
        self.append_log(msg)

    def clear_results(self):
        self.map_ax = None
        self.interval_note.hide()
        for card in self.cards.values():
            card.setText('—')
            card.setToolTip('')
        for bar, value, percent in self.losses.values():
            bar.setValue(0)
            value.setText('—')
            percent.setText('—')
        for canvas in [self.profile, self.heat]:
            canvas.figure.clear()
            canvas.figure.text(0.5, 0.5, RUN_HINT if self.parts else shortcut_hint('Ctrl+I'),
                               fontsize=25, color='#496273', ha='center', va='center')
            canvas.draw_idle()
        self.energy.setText('—')
        if self.parts:
            self.contributions.setText('请检查材料和光源位置，再运行仿真')
            self.hover.setText(f'按 {RUN_HINT} 开始追迹')
            self.device.setText('等待运行')
            self.status.setText(f'{len(self.parts)} 个实体   /   {len(self.view.triangles):,} 个三角面')
        else:
            self.contributions.setText('导入模型后可运行仿真')
            self.hover.setText(shortcut_hint('按 Ctrl+I 导入模型'))
            self.device.setText('等待导入')
            self.status.setText(shortcut_hint('Ctrl+I 导入模型    /    Ctrl+S 保存空白工程'))

    def show_results(self):
        result, cfg = self.result, self.cfg
        stats = result['metrics']
        conv = result.get('convergence')
        repeats=result.get('repeat_batches')
        self.interval_note.setVisible(bool(conv or repeats))
        if repeats:
            self.interval_note.setText('三批平均  ·  见求解日志')
            self.interval_note.setStyleSheet('color:'+BLUE)
            self.interval_note.setToolTip('各批等权合并光通量与网格后重新计算分位数。光路预览取第一批。未作自动收敛判定。')
            self.append_log('三批复核完成。逐像素平均后统计均匀度，未作自动收敛判定。')
        if conv:
            last = conv['rows'][-1]
            text = f"{adaptive.STATUS[conv['status']]} · {conv['batches']} 批\n{adaptive.summary(last)}"
            self.interval_note.setText(text)
            self.interval_note.setStyleSheet('color:' + (GREEN if conv['status']=='converged' else GOLD))
            self.interval_note.setToolTip('约 95% 统计区间。' + conv['interval_note'])
            self.append_log(text.replace('\n','  /  ') + '  ·  约 95% 区间，预览光路取首批。')
        for key, value in self.cards.items():
            if key == 'uniformity' and stats['p90'] == 0:
                value.setText('—')
                value.setToolTip('P90 为零，无法计算均匀度。请增加采样或降低分辨率。')
                continue
            value.setToolTip('')
            raw = stats[key]
            val = raw if key == 'mean' else 100 * raw
            value.setText(f'{val:,.2f}' if val == 0 or 0.01 <= val < 1e5 else f'{val:.3g}')
        emitted = result['emitted']
        self.energy.setText(f'发射  {emitted:.5g} lm')
        for key, (bar, value, percent) in self.losses.items():
            lumens = result[key]
            fraction = lumens / emitted
            bar.setValue(int(np.clip(round(fraction * 10000), 0, 10000)))
            value.setText(f'{lumens:.4f} lm' if 0.0001 <= lumens < 100 or lumens == 0 else f'{lumens:.3g} lm')
            percent.setText(f'{fraction:.2%}')
        self.contributions.setText(f"体散射 {result['scatter_flux']:.4g} lm")
        self.device.setText(result['backend'])
        self.device.setToolTip(result['backend']+'\n'+result.get('backend_note',''))
        rays = result['total_rays']
        p = cfg['pixels']
        self.status.setText(
            f"{rays:,} 条光线     /     {p} × {p} px     /     {measurement_name(cfg)}     /     {result['seconds']:.3f} s"
        )
        self.draw_charts()

    def chart_note(self):
        mode = self.map_mode.currentData()
        index = incident_index(mode)
        if index is not None or mode == 'total':
            stats = self.result['incident_results'][index]['metrics_lx'] if index is not None else self.result['exit_metrics']
            return f"{self.map_mode.currentText()}   ·   均值 {stats['mean']:,.2f} lx   ·   P10/P90 {uniformity_text(stats)}   ·   分区 {stats['tile_mm']:.2g} mm"
        stats = self.result['metrics']
        scope = f"半径 {self.cfg['roi']:g} mm"
        if self.cfg.get('roi_mode') == 'face':
            from assembly import face_label
            scope = face_label(self.cfg)
        return f"{scope}  ·  {stats['tile_mm']:.2g} mm 分区  ·  指向像素查看数值"

    def draw_heat(self):
        if not self.result or self.pages.currentIndex() != 1:
            return
        # Keep the axes on tab switches. Qt and Matplotlib still redraw them
        # at the current size and DPI, including after a hidden resize.
        key = self.map_mode.currentData(), self.scale.currentData(), self.circle.isChecked()
        if key != self._heat_key:
            self.map_ax = draw_map(self.heat.figure, self.cfg, self.result, *key)
            self._heat_key = key
            self.heat.draw_idle()
        self.hover.setText(self.chart_note())

    def draw_profile(self):
        if not self.result or self.pages.currentIndex() != 2:
            return
        method = self.method.currentData()
        key = self.map_mode.currentData(), method
        if key == self._profile_key:
            return
        xy = axes_of(self.cfg)
        self.first.setText('━  ' + ('r' if method == 'radial' else xy[0]))
        self.second.setText('━  ' + xy[1])
        self.second.setVisible(method != 'radial')
        draw_profile(self.profile.figure, self.cfg, self.result, *key)
        self._profile_key = key
        self.profile.draw_idle()

    def draw_charts(self):
        self.draw_heat()
        self.draw_profile()

    def probe(self, event):
        if not self.result:
            return
        if event.inaxes != self.map_ax or event.xdata is None or event.name == 'figure_leave_event':
            self.hover.setText(self.chart_note())
            return
        xy = axes_of(self.cfg)
        p, w = self.cfg['pixels'], self.cfg['width']
        i, j = [max(0, min(p - 1, int((q / w + 0.5) * p))) for q in (event.xdata, event.ydata)]
        x, y = [((k + 0.5) / p - 0.5) * w for k in (i, j)]
        grid, unit = field(self.result, self.map_mode.currentData())
        self.hover.setText(f'{xy[0]} {x:.3g} mm    {xy[1]} {y:.3g} mm  ·  {grid[j, i]:,.4g} {unit}')

    def launch(self, task, cfg=None, path=None, seeds=None):
        if self.worker is not None:
            return
        self.failed = False
        self.error_text = None
        self.worker = Job(task, cfg, path, seeds=seeds)
        if task == 'import' and is_draft(self.project):
            self.worker.draft = deepcopy(self.project)
        self.worker.stage.connect(self.stage)
        self.worker.batch_done.connect(self.batch_progress)
        self.worker.ray_progress.connect(self.ray_progress)
        self.worker.finished.connect(self.finish)
        self.busy(True)
        if task == 'simulate':
            auto = (cfg or {}).get('auto_mode') == 'adaptive' and not seeds
            self.exit_face_key.setEnabled(False)
            self.stop_action.setEnabled(True)
            self.run_button.setIcon(icon('stop', 'white'))
            self.run_button.setText(' 取消复核   Esc' if seeds else ' 停止仿真   Esc')
            self.run_button.setToolTip('停止追迹，只合并已完成的批次' if auto else '停止追迹，保留上次结果')
            self.run_button.setEnabled(True)
            maximum = cfg.get('auto_max', adaptive.DEFAULTS['auto_max']) if auto else 1000
            self.progress.setRange(0, len(seeds) if seeds else maximum)
            self.progress.setValue(0)
        else:
            self.progress.setRange(0, 0)
            self.run_button.setText(' 处理中…')
        self.progress.show()
        self.append_log(
            '开始任务    '
            + {
                'simulate': '运行仿真',
                'new': '新建工程',
                'import': '导入装配',
                'open': '打开工程',
            }[task]
        )
        self.status.setText('首次运行可能需要编译缓存' if task == 'simulate' else '正在准备工程…')
        self.device.setText('正在新建工程…' if task == 'new' else '正在载入网格…')
        self.mark('处理中  ·  图为上次结果' if self.result else '正在准备…', GOLD)
        self.worker.start()

    def ray_progress(self, done, total):
        if not self.worker or self.worker.stop_requested.is_set():
            return
        # A multi-lamp project can exceed the signed integer range of a Qt progress bar.
        self.progress.setValue(done * self.progress.maximum() // total)
        self.status.setText(f'已追迹 {done:,} / {total:,} 条光线   ·   {done / total:.1%}')

    def batch_progress(self, r):
        if not self.worker or self.worker.stop_requested.is_set():
            return
        self.progress.setValue(r['batch'])
        if self.worker.seeds:
            info = (f"复核 {r['batch']}/3    种子 {r['seed']}    {r['rays']:,} 条"
                    f"    亮度均匀度 {uniformity_text(r)}")
            if r['incident_flux'] is not None:
                stats = dict(uniformity=r['incident_uniformity'],
                             uniformity_valid=r.get('incident_uniformity_valid'))
                info += f"    入射 {r['incident_flux']:.7g} lm    照度均匀度 {uniformity_text(stats)}"
            self.append_log(info)
            self.status.setText(info)
            return
        info = adaptive.summary(r)
        self.device.setText(f"第 {r['batch']} / {self.progress.maximum()} 批  ·  {info}")
        self.status.setText(f"累计 {r['cumulative_total_rays']:,} 条光线")
        self.append_log(f"第 {r['batch']} 批  ·  种子 {r['seed']}  ·  {info}  ·  {r['mean']:.2f} cd/m²")

    def stop_simulation(self):
        job = self.worker
        if job is None or job.task != 'simulate' or job.stop_requested.is_set():
            return
        job.stop_requested.set()
        self.stop_action.setEnabled(False)
        self.run_button.setText(' 正在停止…')
        self.run_button.setEnabled(False)
        self.device.setText('正在停止追迹…')
        self.mark('正在停止…', GOLD)
        self.append_log('已请求停止仿真')

    def start(self):
        if self.worker is not None:
            self.stop_simulation()
            return
        if not self.parts or not self.finish_batch_pick():
            return
        self.commit()
        if not self._screen_ready():
            return
        self.launch('simulate', self.project)

    def finish(self):
        job = self.worker
        self.worker = None
        # Stop can arrive after the final device check but before Qt delivers finished.
        # Only an adaptive run can publish completed batches after a stop.
        stopped = job.stopped_empty or (job.stop_requested.is_set() and
                                        not (job.result or {}).get('convergence') and not job.problem)
        try:
            if stopped:
                message = '已取消复核' if job.seeds else '仿真已停止'
                self.device.setText(message)
                self.device.setToolTip('')
                self.status.setText('已保留上次结果' if self.result else '未生成仿真结果')
                self.append_log(f'{message}  ·  {self.status.text()}')
            elif not job.problem:
                self.assign(job)
                if hasattr(job, 'recipe_path'):
                    self.append_log(f'AI 配方已展开为独立工程    {job.path}')
        except Exception as exc:
            job.problem = (str(exc), traceback.format_exc())
        finally:
            self.progress.hide()
            self.stop_action.setEnabled(False)
            self.exit_face_key.setEnabled(self.view.focused_face is not None)
            self.busy(False)
            self.run_button.setIcon(icon('run', 'white'))
            self.run_button.setText(f' 运行仿真   {RUN_HINT}')
            self.run_button.setToolTip(f'运行当前工程   {RUN_HINT}' if self.parts else '请先导入模型或新建带模型的工程')
            self.refresh()
            if stopped:
                self.mark('已停止  ·  保留上次结果' if self.result else '仿真已停止', GOLD)
            job.deleteLater()
        if job.problem:
            self.failed = True
            self.error_text = job.problem
            self.device.setText('操作失败')
            self.status.setText('当前工程已保留' if self.project else '请检查文件后重试')
            self.mark('操作失败  ·  当前工程已保留' if self.project else '操作失败', GOLD)
            self.append_log('操作失败    ' + job.problem[0])
            self.error('无法完成操作', *job.problem)
        if self._close_after_stop:
            self._close_after_stop = False
            self.close()

    def error(self, title_text, message, details=''):
        project_prompt(self, title_text, message, details=details)

    def has_unsaved_changes(self):
        return self.project is not None and (self.project_path is None or self.project != self.saved)

    def confirm(self):
        if not self.finish_batch_pick():
            return False
        self.commit()
        if not self.has_unsaved_changes():
            return True
        answer = project_prompt(
            self, '保存光学工程', f'是否保存“{self.current_name}”的更改？\n选择“不保存”将丢弃未保存的内容。',
            kind='save',
        )
        if answer == W.QDialogButtonBox.Save:
            return bool(self.save_project())
        return answer == W.QDialogButtonBox.Discard

    def prepare_switch(self, task):
        if self.worker is not None:
            return False
        if task == 'import' and is_draft(self.project):
            # Adding the first model continues the draft, including its save location.
            self.commit()
            return True
        return self.confirm()

    def new_project(self):
        if self.worker is not None:
            return
        dialog = NewProjectDialog(self)
        try:
            if dialog.exec_() == W.QDialog.Accepted and self.prepare_switch('new'):
                self.launch('new', cfg=dict(name=dialog.project_name(), template=dialog.template()))
        finally:
            dialog.deleteLater()

    def open_project(self):
        if self.worker is not None:
            return
        path, _ = W.QFileDialog.getOpenFileName(
            self, '打开光学工程或 AI 配方', str(self.last_directory),
            '光学工程或配方 (*.raylab *.json);;RayLab 工程 (*.raylab);;JSON 工程或配方 (*.json)'
        )
        if path and self.prepare_switch('open'):
            self.launch('open', path=path)

    def export_ai(self):
        if not self.parts or self.worker is not None:
            return
        from raylab_ai import project as api
        import uuid
        self.commit()
        parent = W.QFileDialog.getExistingDirectory(self, '选择导出位置，将新建独立的 AI 工程目录', str(DIALOG_DIR))
        if not parent:
            return
        try:
            folder = Path(parent) / ('RayLab-' + uuid.uuid4().hex[:10])
            roles = {f'part{i}': i for i in range(len(self.parts))}
            cfg, _ = api.compile_project(self.project, {}, roles, {}, folder)
            api.write(folder / 'inspect.json', api.summary(cfg, roles))
            api.write(folder / 'recipe.json', dict(schema_version='2.0', extends='project.json',
                      roles=roles, overrides={}))
            self.append_log(f'已导出 AI 工程、网格、参数清单和配方    {folder}')
            self._file_feedback('已导出 AI 工程包', str(folder))
        except Exception as exc:
            self.error('导出 AI 工程包失败', str(exc))

    def import_cad(self, fine=False):
        if self.worker is not None:
            return
        path, _ = W.QFileDialog.getOpenFileName(
            self, '导入模型到当前工程' if is_draft(self.project) else '从模型创建工程',
            str(self.last_directory),
            '三维装配 (*.step *.stp *.npz);;STEP 实体 (*.step *.stp);;预处理网格 (*.npz)',
        )
        if path and self.prepare_switch('import'):
            self.launch('import', cfg=dict(deflection=0.006, angle=0.12) if fine else None, path=path)

    def save_as(self):
        return self.save_project(save_as=True)

    def _save_path(self, save_as):
        if not save_as and self.project_path is not None:
            path = self.project_path
            if (self.file_stamp is not None and path.exists()
                    and path.stat().st_mtime_ns != self.file_stamp):
                answer = project_prompt(
                    self, '工程文件已更改', '磁盘上的工程已被其他程序修改。是否覆盖这些更改？',
                    kind='overwrite',
                )
                if answer != W.QDialogButtonBox.Yes:
                    return None
            return path
        if self.project_path:
            name = self.project_path.with_name(self.project_path.stem + '_副本.raylab')
        else:
            name = self.last_directory / (self.current_name + '.raylab')
        filename, selected = W.QFileDialog.getSaveFileName(
            self, '工程另存为' if save_as else '保存光学工程', str(name),
            f'RayLab 工程 (*.raylab);;{JSON_FILTER}'
        )
        if not filename:
            return None
        path = Path(filename)
        if selected == JSON_FILTER and path.suffix.lower() == '.raylab':
            path = path.with_suffix('.json')
        elif path.suffix.lower() not in ('.raylab', '.json'):
            path = Path(filename + ('.json' if selected == JSON_FILTER else '.raylab'))
        if path != Path(filename):
            # The native picker confirmed only the original name.
            if path.exists() and project_prompt(
                self, '确认覆盖', f'“{path.name}”已存在。是否覆盖？', kind='overwrite',
            ) != W.QDialogButtonBox.Yes:
                return None
        return path

    def _save_json(self, path, doc):
        parent = path.resolve().parent
        # A JSON file must remain usable once this window releases the unpacked files.
        copies = (copy_inputs(doc, parent, only_from=Path(self.bundle_dir.name).resolve())
                  if self.bundle_dir else nullcontext({}))
        with copies as moved:
            if self.template:
                from project_templates import store_mesh
                mesh = store_mesh(parent, self.template, Path(doc['cache']).read_bytes())
                moved[doc['cache']] = str(mesh)
                doc['cache'] = str(mesh)
            for obj, key in project_files(doc):
                target = Path(obj[key]).resolve()
                try:
                    obj[key] = os.path.relpath(target, parent)
                except ValueError:
                    obj[key] = str(target)
            data = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')
            stream = C.QSaveFile(str(path))
            if (
                not stream.open(C.QIODevice.WriteOnly)
                or stream.write(data) != len(data)
                or not stream.commit()
            ):
                raise OSError(stream.errorString())
        return moved

    def save_project(self, *, save_as=False):
        if self.project is None or self.worker is not None or not self.finish_batch_pick():
            return False
        try:
            self.commit()
            if not self._screen_ready():
                return False
            from assembly import validate
            from raylab_ai import schema

            doc = deepcopy(self.project)
            if is_draft(doc):
                validate_draft(doc)
            else:
                validate(doc, self.parts)
                adaptive.settings(doc)
                doc.update(self.file_hardware)
                schema.validate(doc, 'project')
                if not Path(doc['cache']).is_file():
                    raise ValueError('找不到工程的 NPZ 网格，请恢复文件后再保存。')
            path = self._save_path(save_as)
            if path is None:
                return False
            from materials_dialog import LIBRARY
            # Match the canonical parent used when the project is reopened.
            # On macOS /var may be a link to /private/var.
            destination = path.resolve()
            if self.bundle_dir and destination.is_relative_to(Path(self.bundle_dir.name).resolve()):
                raise ValueError('这是工程临时目录，请另选保存位置。')
            if destination == LIBRARY.resolve():
                raise ValueError('请另选文件，避免覆盖个人材料库。')
            if destination == self.recipe_path:
                raise ValueError('请为展开后的工程另选文件，避免覆盖原始 AI 配方。')
            for obj, key in project_files(doc):
                if destination == Path(obj[key]).resolve():
                    raise ValueError('请选择其他文件，避免覆盖工程输入。')
            bundled = path.suffix.lower() == '.raylab'
            if bundled:
                if self.bundle_dir is None:
                    self.bundle_dir = TemporaryDirectory(prefix='raylab-', ignore_cleanup_errors=True)
                with copy_inputs(doc, Path(self.bundle_dir.name).resolve()) as moved:
                    if self.project['cache'] in moved:
                        check_mesh(doc['cache'], self.parts)
                    write_bundle(path, doc)
                self.template = None
            else:
                moved = self._save_json(path, doc)
            if moved:
                # A change of storage location does not invalidate a simulation or undo.
                for cfg in (self.project, self.cfg, self.snapshot, *self.undo_stack, *self.redo_stack):
                    if cfg is not None:
                        for obj, key in project_files(cfg):
                            obj[key] = moved.get(obj[key], obj[key])
            self.saved = deepcopy(self.project)
            self.project_path = path
            self.file_stamp = path.stat().st_mtime_ns
            self.last_directory = path.parent
            self.current_name = path.stem
            self.refresh()
            self.append_log(f'已保存工程    {path}')
            status = '已保存单文件工程' if bundled else '已保存 JSON  ·  请保留引用的文件'
            self._file_feedback(status if self.parts else '已保存  ·  待导入模型', str(path))
            return True
        except Exception as exc:
            self.error('工程保存失败', str(exc))
            return False

    def export_result(self, fmt, surface_index=None):
        self.commit()
        if not self.result or self.cfg != self.project or self.worker is not None:
            return
        if fmt == 'csv' and self.view.focused_face is not None:
            if self._focused_surface is None:
                return
            fmt, surface_index = 'surface', self._focused_surface
        try:
            mode = self.map_mode.currentData()
            method = self.method.currentData()
            ext = 'csv' if fmt in ('profile','history','surface') else fmt
            name = '光通量统计' if fmt == 'json' else self.map_mode.currentText() + ('剖面' if fmt == 'profile' else '分布')
            if fmt == 'history':
                name = '自动收敛记录'
            if fmt == 'surface':
                face = self.result['incident_results'][surface_index]
                name = f"零件 {face['part']} 面 {face['id']} 表面照度"
            folder = self.project_path.parent if self.project_path else DIALOG_DIR
            filename, _ = W.QFileDialog.getSaveFileName(
                self, '导出' + name, str(folder / f'{name}.{ext}'), f'{ext.upper()} (*.{ext})'
            )
            if not filename:
                return
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix('.' + ext)
            from materials_dialog import LIBRARY
            if (path.resolve() in (self.recipe_path, LIBRARY.resolve())
                    or any(path.resolve() == Path(obj[key]).resolve() for obj, key in project_files(self.cfg))
                    or (self.project_path and path.resolve() == self.project_path.resolve())):
                raise ValueError('请另选文件，避免覆盖个人材料库、网格、配光、配方或工程参数。')
            arr, unit = field(self.result, mode)
            horiz, vert = axes_of(self.cfg)
            if fmt == 'surface':
                from surface_receiver import cell_areas, centers_mm
                surface = self.result['incident_surfaces'][surface_index]
                xyz = centers_mm(surface, self.parts[face['part']])
                areas = cell_areas(surface)
                lux = self.result['incident_grids'][surface_index].ravel()
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    stream.write('X_mm,Y_mm,Z_mm,area_mm2,illuminance_lx,flux_lm\n')
                    for start in range(0, len(lux), 65536):
                        sl = slice(start, start + 65536)
                        values = np.column_stack((xyz[sl], areas[sl], lux[sl], areas[sl]*lux[sl]*1.e-6))
                        np.savetxt(stream, values, delimiter=',', fmt='%.12g')
            elif fmt == 'history':
                from engineering_study import export_study
                export_study(self.result['convergence'], path)
            elif fmt == 'png':
                f = Figure(figsize=(8, 7), dpi=200, facecolor=BG)
                draw_map(
                    f, self.cfg, self.result, mode, self.scale.currentData(), self.circle.isChecked(), True
                )
                f.savefig(path, dpi=200, format='png')
            elif fmt == 'csv':
                xy = coord(self.cfg)
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    stream.write(
                        f'{vert}_mm / {horiz}_mm [{unit}],' + ','.join(f'{x:.10g}' for x in xy) + '\n'
                    )
                    np.savetxt(stream, np.column_stack((xy, arr)), delimiter=',', fmt='%.12g')
            elif fmt == 'profile':
                x, a, b = profile_data(self.cfg, arr, method)
                headers = (
                    f'r_mm,{mode}_{unit}'
                    if b is None
                    else f'position_mm,{horiz}_{mode}_{unit},{vert}_{mode}_{unit}'
                )
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    stream.write(headers + '\n')
                    np.savetxt(
                        stream,
                        np.column_stack((x, a) if b is None else (x, a, b)),
                        delimiter=',',
                        fmt='%.12g',
                    )
            else:
                data = {k: v for k, v in self.result.items() if isinstance(v, (int, float, str))}
                data.update(
                    scene=self._report_scene(),
                    convergence=self.result.get('convergence'),
                    repeat_batches=self.result.get('repeat_batches'),
                    camera_sensor=self.result['camera_sensor'],
                    source_budget_lm=[
                        dict(
                            led=int(i) + 1,
                            channel='RGB'[int(ch)],
                            emitted=e,
                            captured=c,
                            escaped=x,
                            absorbed=a,
                            truncated=t,
                        )
                        for i, ch, e, c, x, a, t in self.result['source_budget']
                    ],
                    metrics=self.result['metrics'],
                    exit_metrics_lx=self.result.get('exit_metrics'),
                    incident_metrics_lx=self.result.get('incident_metrics'),
                    incident_results=self.result.get('incident_results', []),
                    receiver_flux_lm=self.result.get('receiver_flux'),
                    receiver_absorbed_lm=self.result.get('receiver_absorbed'),
                    watch_results=[
                        dict(f, flux_lm=self.result['receiver_flux'][f['name']],
                             absorbed_lm=self.result['receiver_absorbed'][f['name']])
                        for f in self.cfg.get('watch_faces', [])
                    ],
                    surface_flux_lm={k:self.result[k].tolist() for k in ('part_incident','part_reflected','part_transmitted','part_surface_absorbed','part_unresolved') if k in self.result},
                    part_absorbed_lm=np.asarray(self.result['part_absorbed']).tolist(),
                    rgb_flux_lm=np.asarray(self.result['channel_flux']).tolist(),
                    rgb_captured_escaped_absorbed_truncated_lm=np.asarray(
                        self.result['channel_budget']
                    ).tolist(),
                    model_note='材料光学参数未经标定。光通量单位 lm，评价区统计为正面亮度 cd/m²。',
                )
                path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8'
                )
            self._file_feedback('已导出 ' + ext.upper(), str(path))
        except Exception as exc:
            self.error('导出失败', str(exc))

    def open_basic(self):
        if self.basic is None:
            from studio import MainWindow as Basic

            self.basic = Basic(updates=self.updates)
        self.basic.showNormal()
        self.basic.raise_()
        self.basic.activateWindow()

    def restore_layout(self):
        self.reset_layout()
        if not self.layout_file.is_file():
            return
        try:
            data = json.loads(self.layout_file.read_text(encoding='utf8'))
            for sp, values in zip((self.horizontal, self.vertical, self.right_split), data['sizes']):
                if len(values) == sp.count() and all(isinstance(v, int) and 0 < v < 50000 for v in values):
                    sp.setSizes(values)
            for w, visible in zip((self.left, self.right, self.output), data['visible']):
                w.setVisible(bool(visible))
        except (OSError, ValueError, KeyError, TypeError):
            self.reset_layout()

    def store_layout(self):
        # Save pane geometry only. Never implicitly save project edits or result data.
        if W.QApplication.platformName() == 'offscreen':
            return
        panes = (self.left, self.right, self.output)
        visible = self.fixed_layout or [not w.isHidden() for w in panes]
        for w in panes:
            w.show()
        sizes = [sp.sizes() for sp in (self.horizontal, self.vertical, self.right_split)]
        try:
            self.layout_file.parent.mkdir(parents=True, exist_ok=True)
            self.layout_file.write_text(json.dumps(dict(sizes=sizes, visible=visible)), encoding='utf8')
        except OSError:
            pass

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
            if self.worker.task == 'simulate':
                # Finish on the GUI thread before prompting or releasing the bundle's mesh.
                self._close_after_stop = True
                self.stop_simulation()
                self.mark('正在停止，随后关闭…', GOLD)
            else:
                self.mark('请在工程载入完成后关闭', GOLD)
        elif self.confirm():
            self.store_layout()
            if self.bundle_dir:
                self.bundle_dir.cleanup()
            event.accept()
        else:
            event.ignore()


def main():
    C.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    C.QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = W.QApplication(sys.argv)
    app.setApplicationName('RayLab')
    app.setApplicationVersion(APP_VERSION)
    app.setStyle('Fusion')
    window = MainWindow()
    available = app.primaryScreen().availableGeometry()
    window.resize(min(1600, available.width() - 20), min(990, available.height() - 65))
    window.show()
    C.QTimer.singleShot(0, window.restore_layout)
    window.updates.start_automatic()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
