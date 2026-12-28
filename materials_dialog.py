"""RayLab material library and per-face optical boundary editors.

The dialogs edit private drafts. Only explicit library actions write to disk.
"""
from copy import deepcopy
import csv
import math
from pathlib import Path

import numpy as np

from app_paths import DIALOG_DIR, USER_DIR
from assembly_plot import Viewport, view_axes
from desktop_ui import NUMBER_FONT
from material_library import FIELDS, KINDS, _optics, load_library, merge_library, save_library
from open_materials import BASE_NM, CATALOG, DEFAULT_RGB
from project_dialog import project_prompt
from surface_tools import (validate_curve, read_curve, mesh_tag,
                           triangles_for, validate_surfaces)
from ui_kit import (C, G, W, Qt, BLUE, GREY, INK, GOLD, STYLE, Combo, Decimal,
                    Integer, row, panel, note, label, divider, pict, make_button, icon)


LIBRARY = USER_DIR / 'data' / 'user_materials.json'
COLORS = {'R': '#bb3342', 'G': '#07825c', 'B': '#1962c3'}
PUBLIC = {r.name: _optics(r.material()) for r in CATALOG.values()}
PUBLIC_GROUPS = {}
for _record in CATALOG.values():
    PUBLIC_GROUPS.setdefault(_record.group, {})[_record.name] = PUBLIC[_record.name]


def _part_caption(project, index):
    return f"#{index}  {project['materials'][index]['name']}"


# Illustrative assumptions from the RayLab workbench and example material file.
PRESETS = {
    'PMMA · 透明': _optics(dict(kind='glass', ior=1.49, mu_a=.001, loading=0.)),
    'PC · 透明': _optics(dict(kind='glass', ior=1.586, mu_a=.002, loading=0.)),
    'PMMA · 表面磨砂': _optics(dict(kind='glass', ior=1.49, mu_a=.001, loading=0., roughness=15.)),
    '乳白扩散件 · 体散射': _optics(dict(kind='glass', ior=1.52, mu_s=3., mu_a=.02)),
    '磨砂扩散件': _optics(dict(kind='glass', ior=1.52, mu_a=.02, mu_s=3., g=.75, roughness=8.)),
    '无吸收透明介质': _optics(dict(kind='glass', ior=1.5)),
    '白色 ABS · 漫反射': _optics(dict(kind='opaque', rho=.83, specular=.05)),
    '白色阻焊层': _optics(dict(kind='opaque', rho=.85, specular=.08)),
    '黑色吸光层': _optics(dict(kind='opaque', rho=.035, specular=.03)),
    '铝镜 · 抛光': _optics(dict(kind='opaque', rho=.90, specular=.98, roughness=.5)),
    '铝板 · 磨砂': _optics(dict(kind='opaque', rho=.80, specular=.55, roughness=12.)),
    '分色反射层': _optics(dict(kind='opaque', rho=.8, specular=.12, roughness=5.,
                            spectral={'R': {'rho': .75}, 'B': {'rho': .82}},
                            curve=[[0,1], [20,.92], [40,.67], [60,.33], [80,.08], [90,0]])),
    '理想漫反射面': _optics(dict(kind='opaque', rho=1., specular=0.)),
    '理想镜面': _optics(dict(kind='opaque', rho=1., specular=1.)),
    '完全吸收面': _optics(dict(kind='opaque', rho=0., specular=0.)),
}


def _dec(title, low, high, step, value=0.):
    w = Decimal()
    w.setAccessibleName(title)
    w.setLocale(C.QLocale.c())
    w.setDecimals(9)
    w.setRange(low, high)
    w.setValue(value)
    w.setSingleStep(step)
    w.setAlignment(Qt.AlignRight)
    w.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
    w.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
    w.setMinimumWidth(72)
    w.setToolTip(f'{title}  ·  {low:g} – {high:g}')
    w.setKeyboardTracking(False)
    return w


def _btn(text, callback, glyph=None, kind='sub'):
    button = make_button(text, callback, glyph, kind)
    button.setAutoDefault(False)
    return button


def _combo(w, key):
    i = w.findData(key)
    if i < 0:
        raise ValueError(f'不支持的选项 {key}')
    w.setCurrentIndex(i)


def _warn(parent, exc):
    project_prompt(parent, '未完成操作', str(exc))


class _IntensityPlot(W.QWidget):
    """Normalized I(theta) in sr^-1. No extrapolation outside measured angles."""
    def __init__(self):
        super().__init__()
        self.samples = []
        self.setMinimumSize(178, 92)
        self.setToolTip('横轴为相对宏观法线的极角，纵轴为相对光强除以峰值。未测角域按零处理。')

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.fillRect(self.rect(), G.QColor('#f7fafe'))
        w, h = self.width()-56, self.height()-37
        f = G.QFont(NUMBER_FONT)
        f.setPixelSize(10)
        p.setFont(f)
        p.translate(29, 17)
        for x in range(0, 91, 30):
            px = x*w/90.
            p.setPen(G.QColor('#d6e3f2'))
            p.drawLine(C.QLineF(px, 0., px, h))
            p.setPen(G.QColor(GREY))
            p.drawText(C.QRectF(px-15, h+2, 30, 14), Qt.AlignCenter, f'{x}°')
        for y in [0., .5, 1.]:
            py = h*(1-y)
            p.setPen(G.QColor('#d6e3f2'))
            p.drawLine(C.QLineF(0., py, w, py))
            p.setPen(G.QColor(GREY))
            p.drawText(C.QRectF(-27, py-7, 22, 14), Qt.AlignRight | Qt.AlignVCenter, f'{y:g}')
        p.drawText(C.QRectF(0, -16, w, 15), Qt.AlignRight, 'I / Imax')
        points = self.samples or [(i, math.cos(math.radians(i))) for i in range(91)]
        peak = max(y for _, y in points)
        line = [C.QPointF(x/90*w, (1.-y/peak)*h) for x, y in points]
        poly = G.QPolygonF([C.QPointF(line[0].x(), h), *line, C.QPointF(line[-1].x(), h)])
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor('#daebff'))
        p.drawPolygon(poly)
        p.setBrush(Qt.NoBrush)
        p.setPen(G.QPen(G.QColor(BLUE if self.isEnabled() else '#9bb2d0'), 1.8))
        p.drawPolyline(G.QPolygonF(line))
        if self.samples and len(points) <= 40:
            p.setBrush(G.QColor('#ffffff'))
            for pt in line:
                p.drawEllipse(pt, 2., 2.)
        p.end()


class _CurveEditor(W.QFrame):
    changed = C.pyqtSignal()

    def __init__(self, wide=False):
        super().__init__()
        self.title = label('', 13, INK, 600)
        self.help = note('两列依次为极角（0–90°，递增）和每单位立体角的相对光强，未测角度按零处理。仅作用于漫反射，假设方位对称。')
        line = row(4)
        self.load = _btn('导入曲线', self._load, 'import')
        self.clear = _btn('恢复朗伯', lambda: self.set_curve([]), kind='mini')
        self.export = _btn('导出', self._export, kind='mini')
        self.plot = _IntensityPlot()
        if wide:
            layout = W.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            line.addWidget(self.title)
            line.addStretch()
            layout.addLayout(line)
            layout.addWidget(self.plot, 1)
            layout.addWidget(self.help)
        else:
            layout = row(12)
            self.setLayout(layout)
            controls = W.QVBoxLayout()
            controls.setSpacing(6)
            controls.addStretch()
            controls.addWidget(self.title)
            controls.addWidget(self.help)
            controls.addLayout(line)
            controls.addStretch()
            layout.addLayout(controls, 3)
            layout.addWidget(self.plot, 2)
        for w in (self.load, self.export, self.clear):
            line.addWidget(w)
        if not wide:
            line.addStretch()
        self.set_curve([])

    def set_curve(self, values):
        self.plot.samples = validate_curve(values)
        self.refresh()
        self.changed.emit()

    def refresh(self):
        values = self.plot.samples
        title = f'已导入 {len(values)} 点' if values else '朗伯分布'
        self.title.setText('漫反射光强  ·  ' + (title if self.isEnabled() else '未启用'))
        self.plot.update()
        self.clear.setEnabled(bool(values))
        self.export.setText('导出曲线' if values else '曲线模板')
        self.export.setToolTip('导出已加载数据' if values else '保存示例朗伯光强曲线模板，非测量值')

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == C.QEvent.EnabledChange and hasattr(self, 'plot'):
            self.refresh()

    def _load(self):
        path = W.QFileDialog.getOpenFileName(self, '载入各向同性散射曲线', '', '光强曲线 (*.csv *.txt *.tsv)')[0]
        if path:
            try:
                self.set_curve(read_curve(path))
            except (ValueError, OSError, csv.Error) as exc:
                _warn(self, exc)

    def _export(self):
        path = W.QFileDialog.getSaveFileName(self, '保存极角和相对光强', 'scatter.csv', 'CSV (*.csv)')[0]
        if path:
            try:
                if Path(path).suffix.lower() != '.csv':
                    raise ValueError('散射曲线请另存为 .csv 文件。')
                with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
                    out = csv.writer(stream)
                    out.writerow(['theta_deg', 'relative_intensity'])
                    out.writerows(self.plot.samples or [(i, round(math.cos(math.radians(i)), 8))
                                                       for i in range(0, 91, 5)])
            except (OSError, ValueError, csv.Error) as exc:
                _warn(self, exc)


class _Dialog(W.QDialog):
    def _init_ui(self, title, glyph, name, hint):
        self.setWindowTitle(title + '  ·  RayLab')
        self.setWindowIcon(icon(glyph))
        self.setStyleSheet(STYLE + """
        QLineEdit:disabled {background:#f5f7fb;color:#8d9caf;}
        QPushButton#sub:disabled,QPushButton#mini:disabled {color:#91a2b7;background:transparent;border-color:transparent;}
        QLineEdit[override="true"] {color:#125dbd;border-color:#9fc3f1;background:#f0f6ff;}
        QLineEdit[override="true"]:disabled {color:#8595a7;border-color:#d6dfea;background:#f5f7fb;}
        """)
        self.setWindowFlags((self.windowFlags() | Qt.WindowMaximizeButtonHint) & ~Qt.WindowContextHelpButtonHint)
        self.body = W.QVBoxLayout(self)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)
        head, line = panel('header', (16, 11, 16, 11), 9, True)
        line.addWidget(pict(glyph, 23))
        line.addWidget(label(title, 16, INK, 600))
        line.addSpacing(10)
        line.addWidget(divider(True, 20))
        part = label(name, 13, BLUE, 600)
        part.setToolTip(name)
        part.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        line.addWidget(part, 1)
        line.addWidget(label(hint, 12))
        self.body.addWidget(head)
        self.main = row(0)
        self.body.addLayout(self.main, 1)

    def _buttons(self, hint):
        foot, line = panel('foot', (15, 8, 15, 8), 9, True)
        self.status = note(hint)
        line.addWidget(self.status, 1)
        self.cancel = _btn('取消', self.reject)
        self.apply = _btn('应用到零件', self.accept, kind='run')
        self.cancel.setFixedSize(82, 33)
        self.apply.setFixedSize(106, 33)
        line.addWidget(self.cancel)
        line.addWidget(self.apply)
        self.body.addWidget(foot)

    def accept(self):
        try:
            self.values()
        except (TypeError, ValueError, OSError) as exc:
            _warn(self, exc)
            return
        super().accept()


class MaterialDialog(_Dialog):
    """Browse reusable optics with or without an assembly and a target part."""
    def __init__(self, project=None, part_index=None, parent=None):
        super().__init__(parent)
        self.project = project or {}
        self.part_index = part_index
        self.original = (deepcopy(self.project['materials'][part_index])
                         if part_index is not None else None)
        self.folder = getattr(parent, 'last_directory', DIALOG_DIR)
        self.personal = {}
        self.load_error = ''
        self._active = None
        self._reference = None
        try:
            if LIBRARY.exists():
                self.personal = load_library(LIBRARY)
        except (TypeError, OSError, ValueError) as exc:
            self.load_error = str(exc)
        target = '独立管理'
        if self.original:
            target = '应用到  ·  ' + _part_caption(project, part_index)
            parts = getattr(parent, 'parts', ())
            if part_index < len(parts) and 'bbox' in parts[part_index]:
                span = np.diff(parts[part_index]['bbox'], axis=0)[0]
                target += '  ·  ' + '×'.join(f'{v:.4g}' for v in span) + ' mm'
        self._init_ui('光学材料库', 'material', target, '公开数据对应特定样品，演示预设仅供试算')
        self._library_panel()
        self._parameters()
        self._buttons('选择材料后可调整参数。应用只更新当前零件，保留表面覆盖和装配关系。')
        if not self.original:
            self.apply.hide()
            self.cancel.setText('关闭')
            self.status.setText('无需打开工程即可管理材料。导入模型后，可在此为选中的零件指定材料。')
        screen = self.screen().availableGeometry()
        self.resize(min(1030, screen.width()-32), min(704, screen.height()-64))
        self._rebuild()
        if self.original:
            self.restore()
        elif self.personal:
            self._select(('personal', next(iter(self.personal))))
        else:
            self._select(('public', next(iter(PUBLIC))))
        self.setAcceptDrops(not self.load_error)

    def _library_panel(self):
        base, left = panel('body', (12, 13, 12, 12), 9)
        base.setFixedWidth(258 if self.screen().availableGeometry().width() < 900 else 278)
        self.main.addWidget(base)
        line = row()
        line.addWidget(label('材料目录', 14, INK, 600))
        line.addStretch()
        self.new = _btn('新建材料', self._new, 'new')
        line.addWidget(self.new)
        left.addLayout(line)
        self.search = W.QLineEdit()
        self.search.addAction(icon('search', GREY), W.QLineEdit.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.setAcceptDrops(False)
        self.search.setPlaceholderText('搜索材料、牌号、厂商或零件')
        self.search.setAccessibleName(self.search.placeholderText())
        left.addWidget(self.search)
        filters = row(6)
        origins = {'all': '全部来源', 'public': '公开数据', 'personal': '个人材料'}
        if self.original:
            origins['project'] = '当前工程'
        self.origin = Combo(dict(origins, preset='演示预设'))
        self.origin.setAccessibleName('按材料来源筛选')
        filters.addWidget(self.origin, 1)
        self.category = Combo({'all': '全部类型', 'glass': '透光', 'opaque': '不透光', 'ignore': '忽略'})
        self.category.setAccessibleName('按材料类型筛选')
        filters.addWidget(self.category, 1)
        left.addLayout(filters)
        self.tree = W.QTreeWidget()
        self.tree.setAccessibleName('材料目录')
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(130)
        self.tree.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.tree.currentItemChanged.connect(self._choose)
        self.search.textChanged.connect(self._filter)
        self.origin.currentIndexChanged.connect(self._filter)
        self.category.currentIndexChanged.connect(self._filter)
        left.addWidget(self.tree, 1)
        self.no_matches = note('没有匹配的材料，请更改关键词或筛选条件。')
        left.addWidget(self.no_matches)
        self.restore_btn = _btn('恢复当前零件参数', self.restore, 'undo')
        self.restore_btn.setVisible(bool(self.original))
        left.addWidget(self.restore_btn)
        left.addWidget(divider())
        files = row(6)
        self.load = _btn('导入材料…', self._import, 'import')
        self.load.setToolTip('选择 JSON 或 CSV，预览后勾选要导入的材料。也可将文件拖入材料库。')
        self.load.setEnabled(not self.load_error)
        files.addWidget(self.load)
        self.export = _btn('导出材料', None, 'export')
        self.export.setToolTip('导出为 JSON 或 CSV')
        menu = W.QMenu(self.export)
        self.export.setMenu(menu)
        for key, caption in [('current', '当前材料…'), ('personal', '个人材料库…'),
                             ('project', '当前工程的全部材料…'), ('preset', '全部演示预设…'),
                             ('plastics', '公开数据 · 光学塑料…'), ('public', '全部公开数据…')]:
            action = menu.addAction(caption)
            action.triggered.connect(lambda _, scope=key: self._export(scope))
            if key == 'personal':
                self.export_personal = action
            elif key == 'project':
                action.setEnabled(bool(self.original))
        files.addWidget(self.export)
        left.addLayout(files)
        self.lib_hint = note('支持 JSON / CSV。个人库单独保存，关闭窗口不会撤回已保存的修改。')
        self.lib_hint.setToolTip(str(LIBRARY))
        if self.load_error:
            self.lib_hint.setText('个人库读取失败，已保护原文件。悬停查看路径及原因。')
            self.lib_hint.setStyleSheet(f'color:{GOLD}')
            self.lib_hint.setToolTip(f'{LIBRARY}\n{self.load_error}')
        left.addWidget(self.lib_hint)
        edge = W.QFrame()
        edge.setObjectName('rule')
        edge.setFixedWidth(1)
        self.main.addWidget(edge)

    def _parameters(self):
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        self.main.addWidget(scroll, 1)
        box, area = panel('body', (16, 12, 16, 12), 9)
        scroll.setWidget(box)
        name = row(7)
        name.addWidget(label('材料名称', 14, INK, 600))
        self.name = W.QLineEdit()
        self.name.setAccessibleName('材料名称')
        self.name.setMaxLength(80)
        self.name.setAcceptDrops(False)
        self.name.setPlaceholderText('输入名称，保存到个人库')
        name.addWidget(self.name, 1)
        self.save = _btn('保存到个人库', self._save, 'save')
        self.save.setToolTip('填写新名称保存副本，保存同名材料时请确认更新。')
        self.rename = _btn('更名', lambda: self._save(rename=True))
        self.rename.setToolTip('修改名称后点击，保存更改并替换旧名称。')
        self.delete = _btn('删除', self._delete)
        for action in (self.save, self.rename, self.delete):
            name.addWidget(action)
        self.name.textChanged.connect(self._actions)
        area.addLayout(name)
        self.reference_panel, line = panel('subbar', (10, 6, 10, 6), 8, True)
        info = W.QVBoxLayout()
        info.setSpacing(2)
        self.citation = note('')
        self.citation.setTextFormat(Qt.RichText)
        self.citation.setOpenExternalLinks(True)
        self.reference_note = note('')
        info.addWidget(self.citation)
        info.addWidget(self.reference_note)
        line.addLayout(info, 1)
        self.sample_button = _btn('按波长取值…', self._sample, 'plot')
        self.sample_button.setToolTip('查看色散曲线，按 RGB 波长重新计算分色折射率和可用的吸收系数。')
        line.addWidget(self.sample_button)
        area.addWidget(self.reference_panel)
        area.addWidget(divider())
        first = row()
        first.addWidget(label('实体类型', 14, INK, 600))
        self.kind = Combo(KINDS)
        self.kind.setMinimumWidth(206)
        first.addWidget(self.kind)
        first.addStretch()
        first.addWidget(_btn('清除分色覆盖', self.clear_overrides, kind='mini'))
        area.addLayout(first)
        table = W.QFrame()
        table.setObjectName('body')
        grid = self.parameter_grid = W.QGridLayout(table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(5)
        grid.addWidget(label('光学参数', 12), 0, 0)
        grid.addWidget(label('单位', 12), 0, 1)
        grid.addWidget(label('通用', 12, INK, 600), 0, 2, Qt.AlignCenter)
        for j, (ch, name) in enumerate(zip('RGB', ['红光', '绿光', '蓝光']), 3):
            grid.addWidget(label(ch + '  ' + name, 12, COLORS[ch], 600), 0, j, Qt.AlignCenter)
        for j in range(2, 6):
            grid.setColumnStretch(j, 1)
        self.base, self.channels = {}, {ch: {} for ch in 'RGB'}
        for i, (key, (name, unit, lo, hi, step, default, kind)) in enumerate(FIELDS.items(), 1):
            grid.addWidget(label(name, 13, INK), i, 0)
            grid.addWidget(label(unit, 12), i, 1)
            base = self.base[key] = _dec(name, lo, hi, step, default)
            base.setMinimumWidth(60)
            base.setObjectName(key)
            grid.addWidget(base, i, 2)
            for j, ch in enumerate('RGB', 3):
                item = self.channels[ch][key] = W.QLineEdit()
                item.setObjectName(ch + '_' + key)
                item.setAccessibleName(ch + ' ' + name)
                item.setAlignment(Qt.AlignRight)
                item.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
                item.setMinimumWidth(60)
                item.setAcceptDrops(False)
                item.setPlaceholderText('继承')
                item.setToolTip(f'{ch}  {name}  ·  {lo:g} – {hi:g}。留空使用通用值。')
                item.textChanged.connect(lambda text, edit=item: self._mark(text, edit))
                grid.addWidget(item, i, j)
        # On small displays scroll just the numeric columns, leaving the actions in view.
        grid_scroll = W.QScrollArea()
        grid_scroll.setWidgetResizable(True)
        grid_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        grid_scroll.setWidget(table)
        area.addWidget(grid_scroll)
        table.ensurePolished()
        grid_scroll.setFixedHeight(grid.sizeHint().height() + grid_scroll.horizontalScrollBar().sizeHint().height())
        self.guide = note('')
        area.addWidget(self.guide)
        area.addWidget(divider())
        self.rough = _dec('表面粗糙度', 0., 45., .5)
        self.rough.setSizePolicy(W.QSizePolicy.Fixed, W.QSizePolicy.Fixed)
        self.rough.setFixedWidth(90)
        line = row(7)
        line.addWidget(label('表面粗糙度', 13, INK, 600))
        line.addWidget(self.rough)
        line.addWidget(label('° RMS', 12))
        line.addStretch()
        line.addWidget(label('近似微法线偏转角，全部通道共用', 12))
        area.addLayout(line)
        self.curve = _CurveEditor()
        area.addWidget(self.curve, 1)
        self.glass_panel, summary = panel('body', space=6)
        summary.addWidget(label('各通道实际使用的参数', 13, INK, 600))
        summary_grid = W.QGridLayout()
        summary_grid.setHorizontalSpacing(12)
        self.glass_values = {}
        for j, text in enumerate(('通道', '折射率', 'μa (mm⁻¹)', '有效 μs (mm⁻¹)', '各向异性 g')):
            summary_grid.addWidget(label(text, 12), 0, j, Qt.AlignRight if j else Qt.AlignLeft)
        for i, ch in enumerate('RGB', 1):
            summary_grid.addWidget(label(ch, 13, COLORS[ch], 600), i, 0)
            for j, key in enumerate(('ior', 'mu_a', 'mu_s', 'g'), 1):
                value = self.glass_values[ch, key] = label('', 13, INK, 500, 'Segoe UI')
                value.setAlignment(Qt.AlignRight)
                summary_grid.addWidget(value, i, j)
        summary.addLayout(summary_grid)
        summary.addStretch()
        area.addWidget(self.glass_panel, 1)
        self.kind.currentIndexChanged.connect(self._kind)
        for key in ('ior', 'mu_a', 'mu_s', 'loading', 'g'):
            self.base[key].valueChanged.connect(self._glass_summary)
            for col in self.channels.values():
                col[key].textChanged.connect(self._glass_summary)

    @staticmethod
    def _mark(text, edit):
        edit.setProperty('override', bool(text.strip()))
        edit.style().unpolish(edit)
        edit.style().polish(edit)

    def _kind(self):
        kind = self.kind.currentData()
        for key, widget in self.base.items():
            on = FIELDS[key][-1] == kind
            widget.setEnabled(on)
            for col in self.channels.values():
                col[key].setEnabled(on)
        self.rough.setEnabled(kind != 'ignore')
        self.sample_button.setEnabled(kind == 'glass')
        self.reference_panel.setVisible(kind == 'glass' and bool(self._reference))
        self.curve.setVisible(kind == 'opaque')
        self.glass_panel.setVisible(kind == 'glass')
        if kind == 'glass':
            self._glass_summary()
            return
        if kind == 'opaque':
            hint = '镜面占比以反射通量为基准，其余反射光按下方分布散射。分色栏留空即继承通用值。'
        else:
            hint = '光线将穿过此实体，不发生表面或体积作用。参数和已设的表面覆盖保留在项目中。'
        self.guide.setStyleSheet(f'font-size:12px;color:{GREY}')
        self.guide.setText(hint)

    def _glass_summary(self):
        if self.kind.currentData() != 'glass':
            return
        absorption = []
        for ch, column in self.channels.items():
            def effective(key):
                raw = column[key].text().strip()
                value = float(raw) if raw else self.base[key].value()
                if not FIELDS[key][2] <= value <= FIELDS[key][3]:
                    raise ValueError
                return value
            for key in ('ior', 'mu_a', 'mu_s', 'g'):
                try:
                    value = effective(key)
                    if key == 'mu_a':
                        absorption.append(value)
                    if key == 'mu_s':
                        value *= effective('loading') / 3.
                    text = f'{value:.6g}'
                except ValueError:
                    text = '请检查'
                self.glass_values[ch, key].setText(text)
        if len(absorption) == 3 and min(absorption) > math.log(100):
            self.guide.setText('强吸收材料。三色光在材料内传播 1 mm 后均剩不到 1%，请核对样品厚度与单位。')
            self.guide.setStyleSheet(f'font-size:12px;color:{GOLD}')
        else:
            self.guide.setText('分色栏留空继承通用值。有效 μs 按 3‰ 参考散射系数乘以添加量与 3‰ 的比值估算。')
            self.guide.setStyleSheet(f'font-size:12px;color:{GREY}')
        self._reference_summary()

    def _show_reference(self):
        for col, width in enumerate((106, 122, 122, 122), 2):
            self.parameter_grid.setColumnMinimumWidth(col, width if self._reference else 0)
        if not self._reference:
            return
        record = CATALOG.get(self._reference['id'])
        self.sample_button.setVisible(bool(record))
        if record:
            self.citation.setText(
                f'<a href="{record.url}" style="color:{BLUE}">RefractiveIndex.INFO ↗</a>'
                f'　{record.citation} · {record.sample}')
            self.citation.setToolTip(
                f'{record.name} · CC0 1.0 · 点击查看原始记录及文献\n{record.url}')
        else:
            self.citation.setText('当前版本未收录此来源，已保留文件中的光学参数。')
            self.citation.setToolTip(self._reference['id'])
        self._reference_summary()

    def _reference_summary(self):
        if not self._reference:
            return
        record = CATALOG.get(self._reference['id'])
        rgb = self._reference['rgb_nm']
        wavelengths = ' / '.join(map(str, rgb))
        if not record:
            self.reference_note.setText(f'来源编号 {self._reference["id"]} · RGB {wavelengths} nm')
            return
        if not all(record.low <= nm <= record.high for nm in rgb):
            self.reference_note.setText(f'RGB {wavelengths} nm 超出此记录范围，保留原值。可重新取值。')
            return
        try:
            changed = any(float(self.channels[ch][field].text()) != val
                          for ch, nm in zip('RGB', rgb) for field, val in record.parameters(nm).items())
        except ValueError:
            changed = True
        source = '由 k 换算吸收' if record.extinction else '未提供吸收，默认 0'
        status = '分色值已调整' if changed else '散射默认 0'
        self.reference_note.setText(
            f'参考采样　通用 {BASE_NM} nm · RGB {wavelengths} nm · {source} · {status}')

    def _sample(self):
        from optical_sampling_dialog import OpticalSamplingDialog
        record = CATALOG[self._reference['id']]
        rgb = self._reference['rgb_nm']
        if not all(record.low <= nm <= record.high for nm in rgb):
            rgb = DEFAULT_RGB
        dialog = OpticalSamplingDialog(record, rgb, self)
        try:
            if dialog.exec_() != W.QDialog.Accepted:
                return
            rgb = dialog.wavelengths()
        finally:
            dialog.deleteLater()
        self._reference['rgb_nm'] = list(rgb)
        for ch, nm in zip('RGB', rgb):
            for key, value in record.parameters(nm).items():
                self.channels[ch][key].setText(str(value))
        self._reference_summary()
        self.status.setText('已更新分色参数。可保存到个人库或应用到零件。' if self.original
                            else '已更新分色参数。可保存到个人库，或导出当前材料。')

    def clear_overrides(self):
        for col in self.channels.values():
            for edit in col.values():
                edit.clear()

    def _actions(self):
        name = self.name.text().strip()
        user = self._active and self._active[0] == 'personal'
        writable = not self.load_error
        self.save.setEnabled(writable and bool(name))
        self.save.setText('更新个人材料' if name in self.personal else '保存到个人库')
        self.rename.setVisible(bool(user))
        self.delete.setVisible(bool(user))
        self.rename.setEnabled(bool(user and writable and name and name not in self.personal))
        self.delete.setEnabled(bool(user and writable))
        self.export_personal.setEnabled(bool(self.personal))

    def _rebuild(self):
        with C.QSignalBlocker(self.tree):
            self.tree.clear()
            self.items = {}
            groups = [('个人材料', 'personal', self.personal)]
            if self.original:
                groups.append(('当前工程', 'project', dict(enumerate(self.project['materials']))))
            groups.extend(('公开 · ' + title, 'public', data) for title, data in PUBLIC_GROUPS.items())
            for kind, title in [('glass', '演示 · 透光'), ('opaque', '演示 · 反射与吸收')]:
                groups.append((title, 'preset', {k: v for k, v in PRESETS.items() if v['kind'] == kind}))
            for title, source, entries in groups:
                group = W.QTreeWidgetItem(self.tree)
                group.setData(0, Qt.UserRole + 2, title)
                group.setData(0, Qt.UserRole + 3, source)
                group.setFlags(Qt.ItemIsEnabled)
                group.setForeground(0, G.QBrush(G.QColor(GREY)))
                group.setBackground(0, G.QBrush(G.QColor('#f1f5fa')))
                for key, entry in entries.items():
                    caption = key
                    if source == 'project':
                        caption = f"#{key}  {entry['name']}"
                        if entry.get('library_name'):
                            caption += '  ·  ' + entry['library_name']
                    item = W.QTreeWidgetItem(group, [caption])
                    self.items[source, key] = item
                    item.setIcon(0, icon('cube' if entry['kind'] == 'glass' else 'material'))
                    item.setData(0, Qt.UserRole, (source, key))
                    item.setData(0, Qt.UserRole + 1, entry['kind'])
                    hint = caption + '\n' + KINDS[entry['kind']]
                    record = CATALOG.get(entry.get('optical_ref', {}).get('id'))
                    keywords = caption + ' ' + title
                    if record:
                        hint += f'\n{record.citation} · {record.sample}'
                        keywords += f' {record.name} {record.aliases} {record.citation} {record.sample} {record.path}'
                    item.setData(0, Qt.UserRole + 2, keywords.casefold())
                    item.setToolTip(0, hint)
                group.setExpanded(source != 'public' or title == '公开 · 光学塑料')
        self._filter()

    def _filter(self):
        query = self.search.text().strip().casefold()
        kind = self.category.currentData()
        origin = self.origin.currentData()
        filtering = bool(query or kind != 'all' or origin != 'all')
        total = 0
        with C.QSignalBlocker(self.tree):
            for i in range(self.tree.topLevelItemCount()):
                group = self.tree.topLevelItem(i)
                matches = 0
                show = origin == 'all' or origin == group.data(0, Qt.UserRole + 3)
                for j in range(group.childCount()):
                    item = group.child(j)
                    visible = (show and (kind == 'all' or item.data(0, Qt.UserRole + 1) == kind)
                               and query in item.data(0, Qt.UserRole + 2))
                    item.setHidden(not visible)
                    matches += visible
                count = f'{matches}/{group.childCount()}' if filtering else str(matches)
                group.setText(0, f'{group.data(0, Qt.UserRole + 2)}  ({count})')
                group.setHidden(not matches and filtering)
                if query or kind != 'all':
                    group.setExpanded(True)
                total += matches
        self.no_matches.setVisible(not total)

    def _can_leave(self):
        if not hasattr(self, '_draft'):
            return True
        try:
            if self.name.text().strip() == self._initial_name and self._parameters_value() == self._draft:
                return True
        except ValueError:
            pass
        return project_prompt(self, '材料参数尚未保存', '放弃当前编辑的名称和参数？已保存的个人材料不受影响。',
                              kind='discard') == W.QDialogButtonBox.Discard

    def _choose(self, item, old):
        key = item.data(0, Qt.UserRole) if item else None
        if not key or key == self._active:
            return
        if not self._can_leave():
            with C.QSignalBlocker(self.tree):
                self.tree.setCurrentItem(self.items.get(self._active))
            return
        self._select(key)

    def _select(self, key):
        self._active = key
        item = self.items.get(key)
        with C.QSignalBlocker(self.tree):
            self.tree.setCurrentItem(item)
            if item:
                self.tree.scrollToItem(item)
        if key is None:
            self._edit('', {'kind': 'opaque'})
            self.name.setFocus()
        else:
            source, index = key
            if source == 'project':
                entry = self.project['materials'][index]
                self._edit(entry.get('library_name', ''), entry)
            else:
                entries = {'personal': self.personal, 'public': PUBLIC, 'preset': PRESETS}
                self._edit(index, entries[source][index])
        self._actions()

    def _new(self):
        if self._can_leave():
            self._select(None)
            self.status.setText('请填写材料名称，选择类型并输入光学参数，然后保存到个人库。')

    def reject(self):
        if self._can_leave():
            super().reject()

    def accept(self):
        if not self.original:
            return
        try:
            material = self.values()
            parts = getattr(self.parent(), 'parts', None)
            if parts and material['kind'] != self.original['kind']:
                from transport_config import check_transport
                materials = list(self.project['materials'])
                materials[self.part_index] = material
                check_transport(dict(self.project, materials=materials), parts)
        except (ValueError, TypeError, OSError) as exc:
            _warn(self, exc)
            return
        W.QDialog.accept(self)


    def _edit(self, name, data):
        d = _optics(data)
        self._draft = d
        self._reference = deepcopy(d.get('optical_ref'))
        self._initial_name = name
        self.name.setText(name)
        _combo(self.kind, d['kind'])
        for key, widget in self.base.items():
            widget.setValue(d[key])
        for ch, column in self.channels.items():
            for key, edit in column.items():
                v = d['spectral'].get(ch, {}).get(key)
                edit.setText('' if v is None else str(v))
        self.rough.setValue(d['roughness'])
        self.curve.set_curve(d['curve'])
        self._kind()
        # Preserve higher precision values loaded from fitted projects until
        # a field is actually changed in the nine-decimal numeric editor.
        self._displayed = {k: w.value() for k,w in self.base.items()}
        self._displayed['roughness'] = self.rough.value()
        self._show_reference()

    def restore(self):
        if self._can_leave():
            self.search.clear()
            self.origin.setCurrentIndex(0)
            self.category.setCurrentIndex(0)
            self._select(('project', self.part_index) if self.original else None)

    def _parameters_value(self):
        for field in [*self.base.values(), self.rough]:
            if field.hasFocus():
                field.interpretText()
        d = {key: widget.value() for key, widget in self.base.items()}
        channels = {}
        for ch, column in self.channels.items():
            for key, edit in column.items():
                if edit.text().strip():
                    try:
                        val = float(edit.text())
                    except ValueError:
                        raise ValueError(f'{ch} 通道{FIELDS[key][0]}需要数字或留空') from None
                    channels.setdefault(ch, {})[key] = val
        d.update(kind=self.kind.currentData(), spectral=channels, roughness=self.rough.value(),
                 curve=self.curve.plot.samples)
        if self._reference and (d['kind'] == 'glass' or d['kind'] == self._draft['kind']):
            d['optical_ref'] = self._reference
        for key, value in self._displayed.items():
            if d[key] == value:
                d[key] = self._draft[key]
        return _optics(d)

    def values(self):
        optics = self._parameters_value()
        if not self.original:
            return optics
        val = deepcopy(self.original)
        val.pop('optical_ref', None)
        val.update(optics)
        name = self.name.text().strip()
        if name:
            val['library_name'] = name
        else:
            val.pop('library_name', None)
        for key in ('roughness', 'spectral', 'curve'):
            if key not in self.original and not val[key]:
                val.pop(key)
        return val

    def _commit(self, entries, name=None):
        if self.load_error:
            raise ValueError('个人库读取失败，请修复后重新打开。')
        # Another window may have updated the library since this dialog was opened.
        current = load_library(LIBRARY) if LIBRARY.exists() else {}
        if current != self.personal:
            raise ValueError('个人库已在其他窗口更新，请先导出当前编辑的材料，再重新打开材料库。')
        LIBRARY.parent.mkdir(parents=True, exist_ok=True)
        save_library(LIBRARY, entries)
        self.personal = entries
        self.search.clear()
        self.origin.setCurrentIndex(0)
        self.category.setCurrentIndex(0)
        self._rebuild()
        if name is not None:
            self._select(('personal', name))
        elif self.original:
            self._select(('project', self.part_index))
        elif self.personal:
            self._select(('personal', next(iter(self.personal))))
        else:
            self._select(('public', next(iter(PUBLIC))))

    def _save(self, *, rename=False):
        try:
            name = self.name.text().strip()
            if not name:
                raise ValueError('请输入个人材料名称')
            entry = self._parameters_value()
            entries = self.personal.copy()
            if rename:
                if not self._active or self._active[0] != 'personal' or name in entries:
                    raise ValueError('请选中个人材料并填写一个新名称。')
                del entries[self._active[1]]
            elif name in entries and project_prompt(
                    self, '更新个人材料', f'用当前参数覆盖个人库中的“{name}”？已有工程的参数不会改变。',
                    kind='overwrite') != W.QDialogButtonBox.Yes:
                return
            entries[name] = entry
            self._commit(entries, name)
            self.status.setText(f'“{name}”已保存到个人库。' + ('点击“应用到零件”更新工程。' if self.original else ''))
        except (OSError, TypeError, ValueError) as exc:
            _warn(self, exc)

    def _delete(self):
        if not self._active or self._active[0] != 'personal':
            return
        name = self._active[1]
        if project_prompt(self, '删除个人材料', f'从个人库中删除“{name}”并放弃当前编辑？已有工程不受影响。',
                          kind='delete') != W.QDialogButtonBox.Yes:
            return
        try:
            self._commit({k: v for k, v in self.personal.items() if k != name})
            self.status.setText(f'已从个人库中删除“{name}”。')
        except (OSError, TypeError, ValueError) as exc:
            _warn(self, exc)

    def _import(self):
        path, _ = W.QFileDialog.getOpenFileName(
            self, '导入材料', str(self.folder), '材料库 (*.json *.csv);;RayLab JSON (*.json);;CSV 表格 (*.csv)')
        if path:
            self.import_file(Path(path))

    def import_file(self, path):
        from material_import_dialog import MaterialImportDialog
        try:
            incoming = load_library(path)
            if not incoming:
                raise ValueError('待导入的材料库为空。')
            dialog = MaterialImportDialog(incoming, self.personal, path, self)
            try:
                if dialog.exec_() != W.QDialog.Accepted or not self._can_leave():
                    return
                selected, policy = dialog.selected_entries(), dialog.conflict_policy()
            finally:
                dialog.deleteLater()
            merged = merge_library(self.personal, selected, policy)
            new_names = [k for k in merged if k not in self.personal]
            replaced = len(selected.keys() & self.personal.keys()) if policy == 'replace' else 0
            if not new_names and not replaced:
                return
            self._commit(merged, new_names[0] if new_names else next(iter(selected)))
            self.folder = Path(path).parent
            self.status.setText(f'已导入个人库，新增 {len(new_names)} 种，更新 {replaced} 种。')
        except (OSError, TypeError, ValueError) as exc:
            _warn(self, exc)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if (not self.load_error and event.possibleActions() & Qt.CopyAction
                and len(urls) == 1 and urls[0].isLocalFile()
                and Path(urls[0].toLocalFile()).suffix.lower() in ('.json', '.csv')):
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        self.dragEnterEvent(event)
        if event.isAccepted():
            path = Path(event.mimeData().urls()[0].toLocalFile())
            C.QTimer.singleShot(0, lambda: self.import_file(path))

    def _export_entries(self, scope):
        if scope == 'current':
            name = self.name.text().strip()
            if not name and self._active and self._active[0] == 'project':
                source = self.project['materials'][self._active[1]]
                name = source['name'].strip()[:80].rstrip()
            if not name:
                raise ValueError('请先填写材料名称。')
            return {name: self._parameters_value()}
        if scope == 'project':
            entries = {}
            for i, m in enumerate(self.project['materials']):
                caption = m.get('library_name', m['name'])
                entries[f'#{i} · {caption}'[:80].rstrip()] = _optics(m)
            return entries
        return {'preset': PRESETS, 'personal': self.personal, 'public': PUBLIC,
                'plastics': PUBLIC_GROUPS['光学塑料']}[scope]

    def _export(self, scope='personal'):
        try:
            entries = self._export_entries(scope)
            if not entries:
                raise ValueError('没有可导出的材料。')
            filename, fmt = W.QFileDialog.getSaveFileName(
                self, f'导出 {len(entries)} 种材料', str(self.folder / 'materials'),
                'RayLab 材料库 (*.json);;Excel CSV 表格 (*.csv)',
                options=W.QFileDialog.DontConfirmOverwrite)
            if not filename:
                return
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix('.csv' if '*.csv' in fmt else '.json')
            if path.suffix.lower() not in ('.json', '.csv'):
                raise ValueError('请使用 .json 或 .csv 扩展名。')
            from raylab_ai.project import refs
            protected = [LIBRARY, getattr(self.parent(), 'project_path', None),
                         getattr(self.parent(), 'recipe_path', None)]
            protected.extend(obj.get(key) for obj, key in refs(self.project))
            if path.resolve() in {Path(p).resolve() for p in protected if p}:
                raise ValueError('请另选文件，避免覆盖个人库、当前工程或工程输入。')
            if path.exists() and project_prompt(
                    self, '确认覆盖', f'“{path.name}”已存在。是否覆盖？',
                    kind='overwrite') != W.QDialogButtonBox.Yes:
                return
            save_library(path, entries)
            self.folder = path.parent
            self.status.setText(f'已导出 {len(entries)} 种材料到 {path.name}')
            self.status.setToolTip(str(path))
        except (OSError, TypeError, ValueError) as exc:
            _warn(self, exc)


class SurfaceDialog(_Dialog):
    """Ordered face assignments. Higher list indices have higher precedence."""
    def __init__(self, project, parts, part_index, triangle_index=None, parent=None):
        super().__init__(parent)
        self.part = parts[part_index]
        self.material = deepcopy(project['materials'][part_index])
        self.rules = self.material.get('surfaces', [])
        self.mesh = self.part['mesh']
        self.tag = mesh_tag(self.part)
        self.face_ids = self.part.get('face_ids')
        self.has_cad = self.face_ids is not None and np.any(self.face_ids >= 0)
        self.busy = True
        self.active = -1
        self._init_ui('表面光学属性', 'cube', _part_caption(project, part_index),
                      'STEP 原始面编号' if self.has_cad else '网格选面  ·  此缓存没有 STEP 面号')
        self._preview()
        self._editor()
        self._buttons('预览中单击可更换当前选区，拖动可旋转模型。覆盖重叠时，列表中靠下的规则优先。')
        self.resize(1050, 662)
        self.busy = False
        if triangle_index is not None:
            seed = int(triangle_index)
            if not 0 <= seed < len(self.mesh):
                raise ValueError('选中的三角片不属于此零件')
            # A pick revisits the winning local rule. Whole-part overrides are
            # useful baselines and should not suppress a subsequent local pick.
            for i in reversed(range(len(self.rules))):
                selector = self.rules[i]['selector']
                if selector['type'] == 'all':
                    continue
                if np.any(triangles_for(self.part, selector) == seed):
                    self._rebuild(i)
                    break
            else:
                self._new(self._seed_selector(seed))
        else:
            self._rebuild(len(self.rules)-1)

    def _preview(self):
        pane, left = panel('body', (14, 12, 12, 12), 7)
        pane.setMinimumWidth(395)
        self.main.addWidget(pane, 5)
        line = row(5)
        line.addWidget(label('选区预览', 14, INK, 600))
        line.addStretch()
        for caption, key in [('等轴', 'iso'), ('俯视', 'top'), ('仰视', 'bottom'), ('适配', 'fit')]:
            line.addWidget(_btn(caption, lambda _, k=key: self.view.orient(k), kind='mini'))
        left.addLayout(line)
        self.view = Viewport()
        self.view.setMinimumSize(342, 217)
        self.view.face_mode = True
        self.view.ray_count = 0
        self.view.clip_axis = -1
        self.view.plane_visible = False
        self.view.facePicked.connect(self._picked)
        bounds = np.asarray(self.part['bbox'], dtype=float)
        center = bounds.mean(axis=0).tolist()
        self.view.model(dict(materials=[self.material], source=center, detector=center,
                             axis='+Y', width=max(np.ptp(bounds, axis=0))*.01), [self.part])
        self.view.selected = -1
        left.addWidget(self.view, 3)
        self.readout = label('单击选面    ·    拖动旋转    ·    滚轮缩放', 12, GREY)
        self.readout.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        left.addWidget(self.readout)
        tool = row(2)
        tool.addWidget(label('表面覆盖', 14, INK, 600))
        tool.addStretch()
        self.up = _btn('上移', lambda: self._move(-1), kind='mini')
        self.down = _btn('下移', lambda: self._move(1), kind='mini')
        self.remove = _btn('删除', self._remove, kind='mini')
        self.add = _btn('新建覆盖', lambda: self._new())
        for btn in (self.up, self.down, self.remove, self.add):
            tool.addWidget(btn)
        left.addLayout(tool)
        self.tree = W.QTreeWidget()
        self.tree.setHeaderLabels(['顺序', '表面', '模式', '粗糙度'])
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.setMinimumHeight(91)
        self.tree.setMaximumHeight(184)
        self.tree.setColumnWidth(0, 48)
        self.tree.setColumnWidth(2, 82)
        self.tree.setColumnWidth(3, 74)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(1, W.QHeaderView.Stretch)
        self.tree.currentItemChanged.connect(self._selected)
        left.addWidget(self.tree, 1)

    def _editor(self):
        self.edit, area = panel('body', (9, 13, 16, 12), 9)
        self.edit.setMinimumWidth(485)
        self.main.addWidget(self.edit, 6)
        line = row(9)
        line.addWidget(label('覆盖名称', 14, INK, 600))
        self.name = W.QLineEdit()
        self.name.setMaxLength(80)
        self.name.setPlaceholderText('未命名时按选面方式显示')
        line.addWidget(self.name)
        area.addLayout(line)
        self.methods = {}
        if self.has_cad:
            self.methods['cad'] = 'STEP · 原始 CAD 面'
        self.methods.update(plane='共面连通区域', smooth='相邻法线夹角', triangle='单个三角片', all='全部表面')
        self.method = Combo(self.methods)
        self.seed = Integer()
        self.seed.setRange(0, len(self.mesh)-1)
        self.seed.setKeyboardTracking(False)
        self.seed.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
        self.seed.setAlignment(Qt.AlignRight)
        self.seed.setFixedWidth(82)
        self.seed_label = label('起始片号', 12)
        self.angle = _dec('相邻法线夹角', 0., 180., 1., 5.)
        self.angle.setSizePolicy(W.QSizePolicy.Fixed, W.QSizePolicy.Fixed)
        self.angle.setFixedWidth(68)
        self.angle_label = label('角度 °', 12)
        line = row(6)
        line.addWidget(self.method, 1)
        for widget in [self.seed_label, self.seed, self.angle_label, self.angle]:
            line.addWidget(widget)
        area.addLayout(line)
        self.where = note('')
        area.addWidget(self.where)
        area.addWidget(divider())
        line = row()
        line.addWidget(label('边界模式', 14, INK, 600))
        self.mode = Combo({'interface': '保留实体界面', 'coat': '不透光反射涂层'})
        line.addWidget(self.mode, 1)
        line.addSpacing(6)
        line.addWidget(label('粗糙度 ° RMS', 12))
        self.rough = _dec('表面粗糙度', 0., 45., .5)
        self.rough.setSizePolicy(W.QSizePolicy.Fixed, W.QSizePolicy.Fixed)
        self.rough.setFixedWidth(80)
        line.addWidget(self.rough)
        area.addLayout(line)
        line = row()
        self.rho = _dec('涂层总反射率', 0., 1., .01, .8)
        self.specular = _dec('镜面占反射比', 0., 1., .01, .05)
        line.addWidget(label('涂层反射率', 13, INK))
        line.addWidget(self.rho, 1)
        line.addSpacing(10)
        line.addWidget(label('镜面占反射比', 13, INK))
        line.addWidget(self.specular, 1)
        area.addLayout(line)
        self.description = note('')
        area.addWidget(self.description)
        area.addWidget(divider())
        self.curve = _CurveEditor(wide=True)
        area.addWidget(self.curve, 1)
        area.addWidget(note('粗糙度采用微法线偏转近似。面参数全部通道共用，光强曲线不含方位、入射角或偏振依赖。', True))
        self.name.textChanged.connect(self._capture)
        for widget in [self.rough, self.rho, self.specular]:
            widget.valueChanged.connect(self._capture)
        self.curve.changed.connect(self._capture)
        self.mode.currentIndexChanged.connect(self._mode)
        self.method.currentIndexChanged.connect(self._method)
        self.seed.valueChanged.connect(self._selection_changed)
        self.angle.valueChanged.connect(self._selection_changed)

    def _mode(self):
        coat = self.mode.currentData() == 'coat'
        self.rho.setEnabled(coat)
        self.specular.setEnabled(coat)
        self.curve.setEnabled(coat or self.material['kind'] == 'opaque')
        if self.material['kind'] == 'ignore':
            text = '当前实体已忽略。请先在材料库中启用实体，再应用表面规则。'
        elif coat:
            text = '涂层阻断透射，未反射部分吸收。反射能量按镜面占比拆分，剩余部分按下方曲线漫反射。'
        elif self.material['kind'] == 'glass':
            text = '保留折射与菲涅耳反射，仅覆盖此面的粗糙度。漫反射曲线不生效。'
        else:
            text = '继承实体反射率和镜面占比，独立指定此面的粗糙度与漫反射光强分布。'
        self.description.setText(text)
        self._capture()

    def _seed_selector(self, seed, preferred=None):
        if self.has_cad and self.face_ids[seed] >= 0 and preferred in (None, 'cad'):
            return dict(type='cad', id=int(self.face_ids[seed]), tag=self.tag)
        mode = preferred if preferred in ('smooth', 'triangle', 'plane') else 'plane'
        result = dict(type=mode, seed=seed, tag=self.tag)
        if mode == 'smooth':
            result['angle'] = self.angle.value()
        return result

    def _picked(self, index, seed):
        if self.active < 0:
            self._new(self._seed_selector(seed))
        else:
            selector = self._seed_selector(seed, self.method.currentData())
            self._switch(selector, orient=False)

    def _method(self):
        if self.busy:
            return
        kind = self.method.currentData()
        if kind == 'all':
            self._switch(dict(type=kind))
        else:
            seed = int(self.selection[0]) if len(self.selection) else 0
            previous = self.rules[self.active]['selector']
            if 'seed' in previous:
                seed = previous['seed']
            if kind == 'cad' and self.face_ids[seed] < 0:
                seed = int(np.flatnonzero(self.face_ids >= 0)[0])
            self._switch(self._seed_selector(seed, kind), orient=False)

    def _switch(self, selector, orient=True):
        self.busy = True
        kind = selector['type']
        _combo(self.method, kind)
        self.seed_label.setText('CAD 面号' if kind == 'cad' else '起始片号')
        self.seed.setMaximum(int(self.face_ids.max()) if kind == 'cad' else len(self.mesh)-1)
        self.seed.setEnabled(kind in ('cad', 'triangle', 'smooth', 'plane'))
        self.seed.setValue(selector.get('id', selector.get('seed', 0)))
        self.seed.setToolTip('编号从 0 开始。也可以直接在预览中单击选面。')
        self.angle.setEnabled(kind == 'smooth')
        self.angle.setValue(selector.get('angle', 5.))
        self.busy = False
        self.rules[self.active]['selector'] = deepcopy(selector)
        self._refresh_preview()
        if orient and kind != 'all' and len(self.selection):
            # A pick in the main viewport can come from the far side of the
            # default preview. Face towards the first facet when it points away.
            seed = self.selection[0] if kind == 'cad' else selector['seed']
            a, b, c = self.mesh[seed].astype(float)
            normal = np.cross(b-a, c-a)
            length = np.linalg.norm(normal)
            if length:
                x, y, z = normal / length
                if view_axes(self.view.azimuth, self.view.elevation)[2] @ (normal/length) < .15:
                    self.view.azimuth = math.degrees(math.atan2(x, z))
                    self.view.elevation = math.degrees(math.asin(min(1., max(-1., y))))
                    self.view.orient('fit')

    def _selection_changed(self):
        if self.busy or self.active < 0:
            return
        kind = self.method.currentData()
        if kind == 'cad':
            selector = dict(type='cad', id=self.seed.value(), tag=self.tag)
        else:
            selector = self._seed_selector(self.seed.value(), kind)
        self.rules[self.active]['selector'] = selector
        self._refresh_preview()

    def _refresh_preview(self):
        selector = self.rules[self.active]['selector']
        kind = selector['type']
        hint = dict(plane='仅扩展与起始片共面且共享边的区域',
                    smooth='连续跨越法线夹角不超过阈值的边，可能沿弧面扩展',
                    triangle='仅覆盖单个网格片，网格变化后须重选', cad='按实体内的 STEP 面号匹配',
                    all='整个实体的所有三角片')[kind]
        try:
            self.selection = triangles_for(self.part, selector)
            self.view.highlight_face(0, self.selection)
            t = self.mesh[self.selection].astype(float)
            area = .5*np.linalg.norm(np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]), axis=1).sum()
            self.readout.setText(f'已选 {len(t):,} / {len(self.mesh):,} 片    ·    面积 {area:.5g} mm²    ·    橙色为预览')
            self.where.setText(hint + '。编号从 0 开始。')
            self.apply.setEnabled(True)
        except ValueError as exc:
            self.selection = np.empty(0, np.int32)
            self.view.clear_face()
            self.where.setText(str(exc))
            self.readout.setText('无匹配区域，请在预览中重新单击选面')
            self.apply.setEnabled(False)
        self._row(self.active)

    def _capture(self):
        if self.busy or self.active < 0:
            return
        rule = self.rules[self.active]
        rule.update(name=self.name.text().strip(), mode=self.mode.currentData(),
                    roughness=self.rough.value(), rho=self.rho.value(), specular=self.specular.value(),
                    curve=self.curve.plot.samples)
        self._row(self.active)

    def _row(self, index):
        rule = self.rules[index]
        selector = rule['selector']
        name = rule.get('name') or self.methods.get(selector['type'], '未知面')
        if not rule.get('name') and ('id' in selector or 'seed' in selector):
            name += ' #' + str(selector.get('id', selector.get('seed')))
        item = self.tree.topLevelItem(index)
        fields = [str(index+1).zfill(2), name, '反射涂层' if rule['mode'] == 'coat' else '原界面',
                  f"{rule.get('roughness', 0.):g}°"]
        for j, caption in enumerate(fields):
            item.setText(j, caption)
        item.setToolTip(1, name)
        item.setForeground(2, G.QBrush(G.QColor(GOLD if rule['mode'] == 'coat' else BLUE)))

    def _selected(self, item, old):
        if item is None or self.busy:
            return
        self._display(self.tree.indexOfTopLevelItem(item))

    def _display(self, index):
        self.busy = True
        self.active = index
        self.up.setEnabled(index > 0)
        self.down.setEnabled(0 <= index < len(self.rules)-1)
        self.remove.setEnabled(index >= 0)
        self.edit.setEnabled(index >= 0)
        if index < 0:
            self.view.clear_face()
            self.where.setText('请单击左侧模型表面，或点击“新建覆盖”后选择目标范围。')
            self.readout.setText('当前全部表面继承实体材料。单击模型可添加覆盖。')
            self.name.clear()
            self.curve.set_curve([])
            self.apply.setEnabled(True)
            self._mode()
            self.busy = False
            return
        rule = self.rules[index]
        self.name.setText(rule.get('name', ''))
        _combo(self.mode, rule['mode'])
        self.rough.setValue(rule.get('roughness', 0.))
        self.rho.setValue(rule.get('rho', .8))
        self.specular.setValue(rule.get('specular', .05))
        self.curve.set_curve(rule.get('curve', []))
        self._mode()
        self._switch(rule['selector'])

    def _rebuild(self, index):
        with C.QSignalBlocker(self.tree):
            self.tree.clear()
            for i in range(len(self.rules)):
                W.QTreeWidgetItem(self.tree)
                self._row(i)
            if index >= 0:
                self.tree.setCurrentItem(self.tree.topLevelItem(index))
        self._display(index)

    def _new(self, selector=None):
        if selector is None:
            selector = self._seed_selector(0)
        self.rules.append(dict(name='', selector=selector, mode='interface',
                               roughness=self.material.get('roughness', 0.),
                               curve=deepcopy(self.material.get('curve', [])),
                               rho=self.material.get('rho', .8), specular=self.material.get('specular', .05)))
        self._rebuild(len(self.rules)-1)

    def _move(self, direction):
        i = self.active
        j = i+direction
        if 0 <= i < len(self.rules) and 0 <= j < len(self.rules):
            self.rules.insert(j, self.rules.pop(i))
            self._rebuild(j)

    def _remove(self):
        if self.active >= 0:
            self.rules.pop(self.active)
            self._rebuild(min(len(self.rules)-1, self.active))

    def values(self):
        validate_surfaces(self.part, dict(self.material, surfaces=self.rules))
        return deepcopy(self.rules)


def main():
    """Optional independent catalog editor without a CAD project or GPU."""
    import sys
    C.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = W.QApplication(sys.argv)
    app.setStyle('Fusion')
    dialog = MaterialDialog()
    dialog.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
