"""RayLab material library and per-face optical boundary editors.

The dialogs edit private drafts. Only explicit library actions write to disk.
"""
from copy import deepcopy
import csv
import json
import math
from pathlib import Path

import numpy as np

from app_paths import USER_DIR
from assembly_plot import Viewport, view_axes
from desktop_ui import NUMBER_FONT
from surface_tools import (number, validate_curve, read_curve, mesh_tag,
                           triangles_for, validate_surfaces)
from ui_kit import (C, G, W, Qt, BLUE, GREY, INK, GOLD, STYLE, Combo, Decimal,
                    Integer, row, panel, note, label, divider, pict, make_button, icon)


LIBRARY = USER_DIR / 'data' / 'user_materials.json'
KINDS = {'opaque': '不透光 · 反射与吸收', 'glass': '透光 · 折射及体散射', 'ignore': '忽略此实体'}
# label, unit, minimum, maximum, step, default, applicable kind
FIELDS = {
    'rho': ('半球反射率', '0–1', 0., 1., .01, .65, 'opaque'),
    'specular': ('镜面占反射比', '0–1', 0., 1., .01, 0., 'opaque'),
    'ior': ('折射率 n', '', 1., 10., .01, 1.5, 'glass'),
    'mu_a': ('吸收系数 μa', 'mm⁻¹', 0., 1e5, .001, 0., 'glass'),
    'mu_s': ('散射系数 μs · 3‰', 'mm⁻¹', 0., 1e5, .1, 0., 'glass'),
    'loading': ('扩散粉比例', '‰', 0., 1000., .1, 3., 'glass'),
    'g': ('各向异性 g', '', -.999, .999, .01, 0., 'glass'),
}
COLORS = {'R': '#bb3342', 'G': '#07825c', 'B': '#1962c3'}


def _part_caption(project, index):
    return project['materials'][index]['name']


def _optics(m):
    """Strip part identity and all geometry-dependent assignments before copying."""
    if not isinstance(m, dict) or not isinstance(m.get('kind'), str) or m['kind'] not in KINDS:
        raise ValueError('材料类型应为 opaque、glass 或 ignore')
    d = dict(kind=m['kind'], roughness=number(m.get('roughness', 0.), 0., 45., '粗糙度'),
             curve=validate_curve(m.get('curve', [])), spectral={})
    for key, (title, _, lo, hi, _, default, _) in FIELDS.items():
        d[key] = number(m.get(key, default), lo, hi, title)
    channels = m.get('spectral', {})
    if not isinstance(channels, dict) or set(channels)-set('RGB'):
        raise ValueError('分色覆盖只接受 R、G、B 三列')
    for ch, values in channels.items():
        if not isinstance(values, dict) or set(values)-set(FIELDS):
            raise ValueError(f'{ch} 通道中有不支持的属性')
        if values:
            d['spectral'][ch] = {}
        for key, value in values.items():
            title, _, lo, hi = FIELDS[key][:4]
            d['spectral'][ch][key] = number(value, lo, hi, f'{ch} 通道{title}')
    return d


PRESETS = {
    '理想漫反射面': _optics(dict(kind='opaque', rho=1., specular=0.)),
    '理想镜面': _optics(dict(kind='opaque', rho=1., specular=1.)),
    '完全吸收面': _optics(dict(kind='opaque', rho=0., specular=0.)),
    '无吸收透明介质': _optics(dict(kind='glass', ior=1.5, mu_a=0., mu_s=0.)),
}


def _library_data(entries):
    if not isinstance(entries, dict):
        raise ValueError('材料库须按名称组织材料')
    result = {}
    for name, data in entries.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 80 or name != name.strip():
            raise ValueError('材料名须为 1 至 80 个字符，首尾不能留空格')
        if not isinstance(data, dict) or set(data) - ({'kind', 'roughness', 'curve', 'spectral'} | set(FIELDS)):
            raise ValueError(f'“{name}”含有不支持的字段，材料库仅保存光学参数')
        result[name] = _optics(data)
    return result


def load_library(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(doc, dict) or doc.get('format') != 'RayLab.materials/1':
        raise ValueError('需要 RayLab.materials/1 格式的 JSON 材料库')
    return _library_data(doc.get('materials'))


def save_library(path, entries):
    """Write a whole validated document or leave the old one untouched."""
    doc = {'format': 'RayLab.materials/1', 'materials': _library_data(entries)}
    content = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    file = C.QSaveFile(str(path))
    if not file.open(C.QIODevice.WriteOnly) or file.write(content) != len(content) or not file.commit():
        raise OSError(file.errorString())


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
    W.QMessageBox.warning(parent, '未完成操作', str(exc))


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
        self.load = _btn('导入 CSV', self._load, 'import')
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
        self.export.setText('导出 CSV' if values else '保存模板')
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
                with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
                    out = csv.writer(stream)
                    out.writerow(['theta_deg', 'relative_intensity'])
                    out.writerows(self.plot.samples or [(i, round(math.cos(math.radians(i)), 8))
                                                       for i in range(0, 91, 5)])
            except (OSError, csv.Error) as exc:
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
    """Library entries are snapshots of optical parameters, independent of parts."""
    def __init__(self, project, part_index, parent=None):
        super().__init__(parent)
        self.original = deepcopy(project['materials'][part_index])
        self._init_ui('光学材料库', 'material', _part_caption(project, part_index), '分色覆盖仅修改对应通道的参数')
        self._library_panel()
        self._parameters()
        self._buttons('内置参数为理想化假设，请按实际材料修改。应用时保留该零件的表面覆盖。')
        self.resize(938, 634)
        self._rebuild()
        self.restore()

    def _library_panel(self):
        base, left = panel('body', (12, 13, 12, 12), 8)
        base.setFixedWidth(242)
        self.main.addWidget(base)
        line = row()
        line.addWidget(label('材料目录', 14, INK, 600))
        line.addStretch()
        self.restore_btn = _btn('恢复零件参数', self.restore, kind='mini')
        line.addWidget(self.restore_btn)
        left.addLayout(line)
        self.tree = W.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(170)
        self.tree.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.tree.currentItemChanged.connect(self._choose)
        left.addWidget(self.tree, 1)
        left.addWidget(divider())
        self.name = W.QLineEdit()
        self.name.setPlaceholderText('个人材料名称')
        self.name.setMaxLength(80)
        left.addWidget(self.name)
        actions = row(6)
        self.save = _btn('保存到个人库', self._save, 'save')
        self.delete = _btn('删除', self._delete)
        actions.addWidget(self.save, 1)
        actions.addWidget(self.delete)
        left.addLayout(actions)
        files = row(6)
        self.load = _btn('导入库', self._import, 'import')
        files.addWidget(self.load)
        files.addWidget(_btn('导出库', self._export, 'export'))
        left.addLayout(files)
        self.lib_hint = note('个人库独立保存，取消应用到零件不会撤回库内更改。')
        self.lib_hint.setToolTip(str(LIBRARY))
        left.addWidget(self.lib_hint)
        bar = W.QFrame()
        bar.setObjectName('rule')
        bar.setFixedWidth(1)
        self.main.addWidget(bar)
        self.personal = {}
        try:
            if LIBRARY.exists():
                self.personal = load_library(LIBRARY)
        except (TypeError, OSError, ValueError) as exc:
            self.lib_hint.setText('无法读取个人库，已保护原文件。请修复后重试。')
            self.lib_hint.setToolTip(f'{LIBRARY}\n{exc}')
            for btn in (self.save, self.delete, self.load):
                btn.setEnabled(False)

    def _parameters(self):
        box, area = panel('body', (18, 13, 18, 12), 8)
        self.main.addWidget(box, 1)
        first = row()
        first.addWidget(label('实体类型', 14, INK, 600))
        self.kind = Combo(KINDS)
        self.kind.setMinimumWidth(206)
        first.addWidget(self.kind)
        first.addStretch()
        first.addWidget(_btn('清除分色覆盖', self.clear_overrides, kind='mini'))
        area.addLayout(first)
        grid = W.QGridLayout()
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
            base.setObjectName(key)
            grid.addWidget(base, i, 2)
            for j, ch in enumerate('RGB', 3):
                item = self.channels[ch][key] = W.QLineEdit()
                item.setObjectName(ch + '_' + key)
                item.setAccessibleName(ch + ' ' + name)
                item.setAlignment(Qt.AlignRight)
                item.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
                item.setMinimumWidth(73)
                item.setPlaceholderText('继承')
                item.setToolTip(f'{ch}  {name}  ·  {lo:g} – {hi:g}。留空使用通用值。')
                item.textChanged.connect(lambda text, edit=item: self._mark(text, edit))
                grid.addWidget(item, i, j)
        area.addLayout(grid)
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
        self.kind.currentIndexChanged.connect(self._kind)
        self.base['mu_s'].valueChanged.connect(self._kind)
        self.base['loading'].valueChanged.connect(self._kind)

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
        self.curve.setEnabled(kind == 'opaque')
        if kind == 'glass':
            mu = self.base['mu_s'].value() * self.base['loading'].value() / 3.
            hint = f'通用有效 μs ≈ {mu:.5g} mm⁻¹。按添加量 / 3‰ 线性估算。表面遵循菲涅耳反射与折射，漫反射曲线不生效。'
        elif kind == 'opaque':
            hint = '镜面占比以反射通量为基准，其余反射光按下方分布散射。分色栏留空即继承通用值。'
        else:
            hint = '光线将穿过此实体，不发生表面或体积作用。参数和已设的表面覆盖保留在项目中。'
        self.guide.setText(hint)

    def clear_overrides(self):
        for col in self.channels.values():
            for edit in col.values():
                edit.clear()

    def _rebuild(self, selected=None):
        with C.QSignalBlocker(self.tree):
            self.tree.clear()
            for title, entries, user in [('个人材料', self.personal, True), ('内置预设  ·  假设值', PRESETS, False)]:
                group = W.QTreeWidgetItem(self.tree, [f'{title}  ({len(entries)})'])
                group.setFlags(Qt.ItemIsEnabled)
                group.setForeground(0, G.QBrush(G.QColor(GREY)))
                group.setBackground(0, G.QBrush(G.QColor('#f1f5fa')))
                for name, entry in entries.items():
                    item = W.QTreeWidgetItem(group, [name])
                    item.setIcon(0, icon('cube' if entry['kind'] == 'glass' else 'material'))
                    item.setData(0, Qt.UserRole, (user, name))
                    item.setToolTip(0, name)
                    if user and name == selected:
                        self.tree.setCurrentItem(item)
                group.setExpanded(True)

    def _choose(self, item, old):
        if item is None or not item.data(0, Qt.UserRole):
            return
        user, name = item.data(0, Qt.UserRole)
        self._edit(name, (self.personal if user else PRESETS)[name])

    def _edit(self, name, data):
        d = _optics(data)
        self._draft = d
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

    def restore(self):
        self.tree.setCurrentItem(None)
        self._edit('', self.original)

    def values(self):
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
        for key, value in self._displayed.items():
            if d[key] == value:
                d[key] = self._draft[key]
        val = deepcopy(self.original)
        val.update(_optics(d))
        for key in ('roughness', 'spectral', 'curve'):
            if key not in self.original and not val[key]:
                val.pop(key)
        return val

    def _commit(self, entries, name=None):
        LIBRARY.parent.mkdir(parents=True, exist_ok=True)
        save_library(LIBRARY, entries)
        self.personal = entries
        self._rebuild(name)
        self.status.setText(f'已保存 {len(entries)} 种个人材料。库文件位于 {LIBRARY.name}。')

    def _save(self):
        try:
            name = self.name.text().strip()
            if not name:
                raise ValueError('请输入个人材料名称')
            entry = _optics(self.values())
            if name in self.personal and W.QMessageBox.question(
                    self, '更新个人材料', f'是否覆盖个人库中的“{name}”？') != W.QMessageBox.Yes:
                return
            self._commit({**self.personal, name: entry}, name)
        except (OSError, TypeError, ValueError) as exc:
            _warn(self, exc)

    def _delete(self):
        item = self.tree.currentItem()
        selected = item.data(0, Qt.UserRole) if item else None
        if not selected or not selected[0]:
            _warn(self, '请先在目录中选中一条个人材料。')
            return
        name = selected[1]
        if W.QMessageBox.question(self, '删除个人材料', f'从个人材料库中删除“{name}”？') == W.QMessageBox.Yes:
            try:
                self._commit({k:v for k,v in self.personal.items() if k != name})
                self.restore()
            except OSError as exc:
                _warn(self, exc)

    def _import(self):
        path = W.QFileDialog.getOpenFileName(self, '导入并合并个人材料库', '', '材料库 (*.json)')[0]
        if path:
            try:
                data = load_library(path)
                if not data:
                    raise ValueError('待导入的材料库为空')
                collisions = len(set(data) & self.personal.keys())
                if collisions and W.QMessageBox.question(self, '合并个人库',
                        f'有 {collisions} 种个人材料同名，是否用导入值覆盖并合并？') != W.QMessageBox.Yes:
                    return
                key = next(iter(data))
                self._commit({**self.personal, **data}, key)
                self._edit(key, data[key])
            except (OSError, TypeError, ValueError) as exc:
                _warn(self, exc)

    def _export(self):
        data = self.personal
        if not data:
            _warn(self, '请先将参数保存到个人库，再导出。')
            return
        path = W.QFileDialog.getSaveFileName(self, '导出全部个人材料', 'materials.json', '材料库 (*.json)')[0]
        if path:
            try:
                save_library(path, data)
            except (OSError, ValueError) as exc:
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
        self.view.grid_visible = self.view.plane_visible = False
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
    first = dict(PRESETS['理想漫反射面'], name='独立材料编辑')
    dialog = MaterialDialog({'materials': [first]}, 0)
    dialog.apply.hide()
    dialog.cancel.setText('关闭')
    dialog.restore_btn.setText('恢复初始参数')
    dialog.lib_hint.setText('保存、删除与导入会立即更新个人库。内置预设为只读。')
    dialog.status.setText('内置材料均为演示假设。使用“保存到个人库”写入当前材料。')
    dialog.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
