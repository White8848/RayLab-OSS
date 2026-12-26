"""Draw and position one planar contour in the selected face's local coordinates."""
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon

from app_paths import DIALOG_DIR
from contour_io import MAX_POINTS, normalize_contour, read_contour, write_contour
from optimize_mesh import plane_axes
from ui_kit import (C, W, Qt, BLUE, GREY, INK, GOLD, Canvas, Combo, Decimal,
                    label, make_button, note, panel, row)


class _Fit(C.QThread):
    """Compute the constrained contour without accessing widgets in the worker."""
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.result = self.error = None

    def run(self):
        try:
            from contour_fit import fit_contour
            self.result = fit_contour(**self.params)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class ContourDialog(W.QDialog):
    def __init__(self, info, contour=(), parent=None, *, validate=None, fit_params=None,
                 last_fit=None, clearance=.2):
        super().__init__(parent)
        self.outline = info['outline']
        self.validate = validate
        self.contour = ()
        self.points, self.closed = (), False
        self.history = []
        self.bounds = None
        self.fit_params = fit_params
        self.last_fit = last_fit
        self.fit_worker = None
        self.closing = False
        self.setWindowTitle('RayLab  ·  自定义变形轮廓与自动避让')
        bounds = self.screen().availableGeometry()
        self.resize(min(bounds.width() - 30, 980), min(bounds.height() - 64, 774))
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header, top = panel('header', (14, 10, 14, 10), 12, True)
        layout.addWidget(header)
        top.addWidget(label('轮廓绘制   /   局部 U、V 坐标（mm）', 14, INK, 600))
        self.legend = label('蓝色为拟合区域    ·    红色为结构投影    ·    黄色为避让间距', 12, GREY)
        top.addWidget(self.legend)
        self.cursor_pos = label('', 12, BLUE)
        top.addStretch()
        top.addWidget(self.cursor_pos)

        body = row(0)
        layout.addLayout(body, 1)
        view, plot = panel('body', (12, 8, 10, 10), 8)
        body.addWidget(view, 1)
        self.canvas = Canvas()
        self.canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.canvas.setCursor(Qt.CrossCursor)
        plot.addWidget(self.canvas, 1)
        self.ax = self.canvas.figure.add_axes([.135, .135, .82, .825])
        self.canvas.mpl_connect('button_press_event', self.click)
        self.canvas.mpl_connect('button_release_event', self.release)
        self.canvas.mpl_connect('motion_notify_event', self.move_pointer)
        self.canvas.mpl_connect('scroll_event', self.zoom)
        plot.addWidget(note('单击描点，点首点闭合。闭合后可拖动顶点，滚轮缩放视图。轮廓须避开孔洞，不可自交。'))
        def coord(v):
            return '(' + ', '.join(f'{a:.6g}' if abs(a) >= 1.e-6 else '0' for a in v) + ')'

        u, v = plane_axes(info['normal']).T
        plot.addWidget(note(f'原点 XYZ = {coord(info["center"])} mm    ·    U = {coord(u)}    ·    V = {coord(v)}'))

        self.tools, side = panel('subbar', (14, 12, 14, 12), 6)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.tools)
        scroll.setFixedWidth(280)
        body.addWidget(scroll)
        if fit_params is not None:
            side.addWidget(label('自动避让', 14, INK, 600))
            self.fit_scope = Combo({'face': '整个 CAD 面', 'contour': '当前闭合轮廓内'})
            self.fit_scope.setAccessibleName('自动避让范围')
            side.addWidget(self.fit_scope)
            spacing = row(6)
            spacing.addWidget(label('避让间距 (mm)', 12, INK))
            self.clearance = Decimal()
            self.clearance.setAccessibleName('避让间距 (mm)')
            self.clearance.setDecimals(5)
            self.clearance.setRange(0., 1.e8)
            self.clearance.setSingleStep(.05)
            self.clearance.setAlignment(Qt.AlignRight)
            self.clearance.setValue(clearance)
            self.clearance.setKeyboardTracking(False)
            self.clearance.valueChanged.connect(self.redraw)
            spacing.addWidget(self.clearance, 1)
            side.addLayout(spacing)
            self.fit_button = make_button('避让结构并拟合', self.start_fit, kind='run')
            side.addWidget(self.fit_button)
            side.addWidget(note(f"外凸 {fit_params['outward']:g}、内凹 {fit_params['inward']:g}、"
                                f"最小壁厚 {fit_params['wall']:g} mm。按完整行程检查，沿面避开 CAD 边界和障碍投影。"
                                "修改间距或轮廓后需重新拟合以保证间距。"))
            side.addSpacing(4)
        side.addWidget(label('手动描点', 14, INK, 600))
        actions = row(6)
        self.undo_button = make_button('撤销', self.undo, kind='sub', shortcut='Ctrl+Z')
        self.close_button = make_button('闭合', self.close_loop, kind='sub')
        self.clear_button = make_button('清空重绘', self.clear, kind='sub')
        for button in (self.undo_button, self.close_button, self.clear_button):
            actions.addWidget(button)
        side.addLayout(actions)
        self.entry = W.QLineEdit()
        self.entry.setPlaceholderText('输入 U, V，例如 2.5, -1')
        self.entry.setAccessibleName('输入局部坐标 U, V（mm）')
        self.entry.returnPressed.connect(self.add_entry)
        line = row(6)
        line.addWidget(self.entry, 1)
        self.add_button = make_button('加点', self.add_entry, kind='sub')
        line.addWidget(self.add_button)
        side.addLayout(line)
        side.addWidget(make_button('适配视图', self.fit, kind='sub'))
        side.addSpacing(4)
        side.addWidget(label('轮廓文件', 14, INK, 600))
        self.import_mode = Combo({'local': '导入时保留局部 U、V 坐标', 'center': '导入时将轮廓居中到原点'})
        self.import_mode.setAccessibleName('导入坐标方式')
        side.addWidget(self.import_mode)
        files = row(6)
        files.addWidget(make_button('导入…', self.import_file, kind='sub'))
        self.export_button = make_button('导出 CSV…', self.export_file, 'save', 'sub')
        files.addWidget(self.export_button)
        side.addLayout(files)
        side.addWidget(note('CSV、TXT 每行一对 U、V 坐标（mm）。DXF 只读单条闭合轮廓。'))
        side.addSpacing(4)
        side.addWidget(label('位置与尺寸', 14, INK, 600))

        def number(caption, low, high, step):
            box = Decimal()
            box.setDecimals(8)
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setAlignment(Qt.AlignRight)
            box.setAccessibleName(caption)
            box.setKeyboardTracking(False)
            box.setMinimumWidth(90)
            box.valueChanged.connect(self.redraw)
            line = row(6)
            line.addWidget(label(caption, 12, INK))
            line.addWidget(box, 1)
            side.addLayout(line)
            return box

        self.du = number('平移 U (mm)', -1.e8, 1.e8, .1)
        self.dv = number('平移 V (mm)', -1.e8, 1.e8, .1)
        self.scale = number('等比缩放 (%)', .000001, 1.e7, 5.)
        self.center_button = make_button('移到原点', self.center, kind='sub')
        self.reset_button = make_button('复位', self.reset_transform, kind='sub')
        align = row(6)
        align.addWidget(self.center_button)
        align.addWidget(self.reset_button)
        side.addLayout(align)
        side.addWidget(note('闭合后可平移，或围绕轮廓包围盒中心缩放。'))
        side.addStretch()

        foot, buttons = panel('foot', (14, 10, 14, 10), 8, True)
        layout.addWidget(foot)
        self.status = note('')
        self.status.setMinimumHeight(38)
        buttons.addWidget(self.status, 1)
        self.apply_button = make_button('使用轮廓', self.apply, kind='run')
        buttons.addWidget(self.apply_button)
        self.cancel_button = make_button('取消', self.reject, kind='sub')
        buttons.addWidget(self.cancel_button)
        for button in self.findChildren(W.QPushButton):
            button.setAutoDefault(False)
        if len(contour):
            self.points = tuple(map(tuple, normalize_contour(contour)))
            self.closed = True
        self.reset_transform()

    def start_fit(self):
        if self.fit_worker is not None or self.fit_params is None:
            return
        limited = self.fit_scope.currentData() == 'contour'
        if limited and not self.closed:
            self.status.setText('请先闭合当前轮廓，或选择整个 CAD 面。')
            return
        params = dict(self.fit_params, clearance=self.clearance.value(),
                      contour=self.coordinates() if limited else ())
        self.tools.setEnabled(False)
        self.canvas.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.fit_button.setText('正在拟合…')
        self.status.setText('正在检查壁厚和周围结构，拟合最大可用轮廓…')
        self.fit_worker = _Fit(params)
        self.fit_worker.finished.connect(self.finish_fit)
        self.fit_worker.start()

    def finish_fit(self):
        job, self.fit_worker = self.fit_worker, None
        job.deleteLater()
        self.tools.setEnabled(True)
        self.canvas.setEnabled(True)
        self.apply_button.setEnabled(self.closed)
        self.fit_button.setText('避让结构并拟合')
        if self.closing:
            super().reject()
            return
        if job.error:
            self.status.setText(f'未更改轮廓。{job.error}')
            return
        result = job.result
        record = {key: job.params[key] for key in ('outward', 'inward', 'wall')}
        record.update(clearance_mm=job.params['clearance'], area_mm2=result.area_mm2,
                      components=result.components, cuts=result.cuts,
                      limit_uv_mm=np.asarray(job.params['contour']).tolist())
        self.last_fit = (record, result)
        self.replace(result.points, True, fit=True)

    def current_fit(self):
        if not self.last_fit or not self.closed:
            return None
        record, result = self.last_fit
        if (self.clearance.value() == record['clearance_mm']
                and np.array_equal(result.points, self.coordinates())):
            return self.last_fit
        return None

    def reject(self):
        if self.fit_worker is None:
            super().reject()
        else:
            # Leave the dialog alive until the geometry thread has returned.
            self.closing = True
            self.cancel_button.setEnabled(False)
            self.status.setText('正在等待几何检查结束，本次修改将丢弃。')

    def closeEvent(self, event):
        if self.fit_worker is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)

    def coordinates(self):
        p = np.asarray(self.points, dtype=float).reshape(-1, 2)
        if not self.closed or (self.scale.value() == 100 and not self.du.value() and not self.dv.value()):
            return p
        middle = (p.min(0) + p.max(0)) / 2
        return middle + (p - middle) * (self.scale.value() / 100) + [self.du.value(), self.dv.value()]

    def set_transform(self, du, dv, scale):
        for box, value in zip((self.du, self.dv, self.scale), (du, dv, scale)):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        self.redraw()

    def reset_transform(self):
        self.set_transform(0., 0., 100.)

    def center(self):
        p = np.asarray(self.points)
        u, v = -(p.min(0) + p.max(0)) / 2
        self.set_transform(u, v, self.scale.value())

    def replace(self, points, closed=False, *, fit=False):
        self.history.append((self.points, self.closed, self.du.value(), self.dv.value(), self.scale.value()))
        self.history = self.history[-1024:]
        self.points, self.closed = tuple(map(tuple, points)), closed
        if fit:
            self.bounds = None
        self.reset_transform()

    def undo(self):
        if self.history:
            self.points, self.closed, du, dv, scale = self.history.pop()
            self.bounds = None
            self.set_transform(du, dv, scale)

    def clear(self):
        self.replace((), fit=True)

    def redraw(self):
        self.drag = None
        p = self.coordinates()
        n = len(p)
        if self.fit_params is not None:
            if not self.closed:
                self.fit_scope.setCurrentIndex(0)
            self.fit_scope.model().item(1).setEnabled(self.closed)
        self.undo_button.setEnabled(bool(self.history))
        self.close_button.setEnabled(not self.closed and n >= 3)
        self.clear_button.setEnabled(n > 0)
        self.entry.setEnabled(not self.closed)
        self.add_button.setEnabled(not self.closed)
        for control in (self.apply_button, self.export_button, self.du, self.dv, self.scale,
                        self.center_button, self.reset_button):
            control.setEnabled(self.closed)
        self.ax.clear()
        self.ax.set_aspect('equal')
        current = self.current_fit()
        preview = getattr(current[1], 'preview', None) if current else None
        self.legend.setVisible(preview is not None)
        if preview is not None:
            overlay, extent = preview
            colors = ListedColormap(['#ffffff00', '#ffe7a5', '#f5b4ab'])
            image = self.ax.imshow(overlay, origin='lower', extent=extent, cmap=colors,
                                   vmin=0, vmax=2, interpolation='nearest', zorder=-2)
            image.sticky_edges.x.clear()
            image.sticky_edges.y.clear()
            self.ax.autoscale(enable=True)
        self.ax.add_collection(LineCollection(self.outline, colors='#758da6', linewidths=1.15))
        self.ax.axhline(0., color='#d2dce6', lw=.7)
        self.ax.axvline(0., color='#d2dce6', lw=.7)
        self.ax.set_xlabel('U (mm)', fontsize=9, labelpad=2)
        self.ax.set_ylabel('V (mm)', fontsize=9, labelpad=2)
        self.ax.tick_params(labelsize=8, colors=GREY)
        self.ax.grid(color='#edf2f8', linewidth=.6)
        self.ax.set_axisbelow(True)
        self.guide, = self.ax.plot([], [], color=BLUE, ls='--', lw=.9)
        if self.closed:
            self.polygon = Polygon(p, closed=True, facecolor='#deedff', edgecolor=BLUE, lw=1.6, alpha=.78)
            self.ax.add_patch(self.polygon)
            self.grips, = self.ax.plot(*p.T, 'o', ms=4 if n <= 64 else 2, mfc='white', mec=BLUE)
            center = (p.min(0) + p.max(0)) / 2
            self.ax.plot(*center, '+', color=BLUE, ms=9)
            w, h = np.ptp(p, axis=0)
            if current:
                result = current[1]
                self.status.setText(f'拟合面积 {result.area_mm2:.5g} mm²    ·    {result.components} 个可用区，'
                                    f'保留最大区域    ·    {result.cuts} 条避让槽')
            else:
                text = f'已闭合    {n} 点    ·    宽 {w:.5g} mm    高 {h:.5g} mm'
                if self.last_fit:
                    text += '    ·    修改后请重新拟合以确认间距。'
                self.status.setText(text)
        else:
            if n:
                self.ax.plot(*p.T, 'o-', color=BLUE, ms=4)
                self.ax.plot(*p[0], 'o', mfc='white', mec=GOLD, mew=1.6, ms=7)
            empty = '从整个 CAD 面自动拟合，也可描点或导入轮廓。' if self.fit_params else '在图中描点，或从文件导入。'
            self.status.setText(f'已绘制 {n} 点，尚未闭合。' if n else empty)
        self.ax.autoscale_view()
        if self.bounds:
            self.ax.set_xlim(self.bounds[0])
            self.ax.set_ylim(self.bounds[1])
        self.canvas.draw_idle()

    def fit(self):
        self.bounds = None
        self.redraw()

    def zoom(self, event):
        if event.inaxes is not self.ax or self.drag is not None:
            return
        factor = .8 if event.step > 0 else 1.25
        middle = np.array([[event.xdata], [event.ydata]])
        limits = np.array((self.ax.get_xlim(), self.ax.get_ylim()))
        uv = middle + factor * (limits - middle)
        if np.min(np.ptp(uv, axis=1)) < .00001 or np.max(np.abs(uv)) > 1.e9:
            return
        self.bounds = tuple(uv)
        self.ax.set_xlim(uv[0])
        self.ax.set_ylim(uv[1])
        self.canvas.draw_idle()

    def click(self, event):
        if self.fit_worker is not None or event.inaxes is not self.ax or event.button != 1:
            return
        if self.closed:
            pixels = self.ax.transData.transform(self.coordinates())
            distance = np.linalg.norm(pixels - [event.x, event.y], axis=1)
            if distance.min() < 8:
                self.drag = (distance.argmin(), event.x, event.y)
            return
        if len(self.points) >= 3:
            distance = np.linalg.norm(self.ax.transData.transform(self.points[0]) - [event.x, event.y])
            if distance < 8 or event.dblclick:
                self.close_loop()
                return
        self.add_point(event.xdata, event.ydata)

    def release(self, event):
        if self.drag is None:
            return
        idx, x, y = self.drag
        if event.inaxes is not self.ax or np.hypot(event.x-x, event.y-y) < 2:
            self.redraw()
            return
        # Edit displayed millimetres. Undo restores the original import and
        # transform together, without applying the transform a second time.
        p = self.coordinates()
        p[idx] = event.xdata, event.ydata
        try:
            loop = normalize_contour(p)
        except ValueError as exc:
            self.redraw()
            self.status.setText(str(exc))
            return
        self.replace(loop, True)

    def move_pointer(self, event):
        if event.inaxes is self.ax:
            self.cursor_pos.setText(f'U  {event.xdata:.3f}     V  {event.ydata:.3f}')
        else:
            self.cursor_pos.clear()
        if self.drag is not None and event.inaxes is self.ax:
            p = self.coordinates()
            p[self.drag[0]] = event.xdata, event.ydata
            self.polygon.set_xy(p)
            self.grips.set_data(*p.T)
            self.canvas.draw_idle()
        if self.closed or not self.points:
            return
        if event.inaxes is self.ax:
            u, v = self.points[-1]
            self.guide.set_data([u, event.xdata], [v, event.ydata])
        else:
            self.guide.set_data([], [])
        self.canvas.draw_idle()

    def add_entry(self):
        try:
            u, v = map(float, self.entry.text().replace('，', ' ').replace(',', ' ').split())
            if not np.isfinite([u, v]).all():
                raise ValueError
        except ValueError:
            self.status.setText('请输入两个有限数值，例如 2.5, -1。')
            return
        self.add_point(u, v)
        self.entry.clear()

    def add_point(self, u, v):
        if not max(abs(u), abs(v)) <= np.finfo(np.float32).max:
            self.status.setText('输入坐标超出网格可用范围。')
        elif len(self.points) >= MAX_POINTS:
            self.status.setText(f'轮廓最多支持 {MAX_POINTS} 点。请闭合或撤销。')
        elif self.points and np.allclose(self.points[-1], (u, v), rtol=0., atol=1.e-10):
            self.status.setText('该点与上一点重合。')
        else:
            self.replace((*self.points, (u, v)))

    def close_loop(self):
        try:
            self.replace(normalize_contour(self.points), True)
        except ValueError as exc:
            self.status.setText(str(exc))

    def import_file(self):
        path, _ = W.QFileDialog.getOpenFileName(self, '导入轮廓', str(DIALOG_DIR), '平面轮廓 (*.csv *.txt *.dxf)')
        if not path:
            return
        try:
            points = read_contour(path)
            if np.max(np.abs(points)) > np.finfo(np.float32).max:
                raise ValueError('导入坐标超出网格可用范围。')
            if self.import_mode.currentData() == 'center':
                points = points - (points.min(0) + points.max(0)) / 2
            self.replace(points, True, fit=True)
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(self, '轮廓导入失败', str(exc))

    def export_file(self):
        path, _ = W.QFileDialog.getSaveFileName(self, '导出轮廓', str(DIALOG_DIR / 'contour.csv'), 'CSV (*.csv)')
        if path:
            try:
                write_contour(Path(path), self.coordinates())
                self.status.setText(f'已导出 {Path(path).name}')
            except (OSError, ValueError) as exc:
                W.QMessageBox.warning(self, '轮廓导出失败', str(exc))

    def apply(self):
        try:
            p = normalize_contour(self.coordinates())
            if self.validate:
                p = self.validate(p)
            self.contour = tuple(map(tuple, p.tolist()))
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.accept()
