"""Interactive single-plane optimization and comparison for the assembly studio."""
from copy import deepcopy
import math
import traceback

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Ellipse, Polygon

from app_paths import DIALOG_DIR
from optimize_export import save_variant
from optimize_mesh import check_contour, describe, plane_axes
from optimize_region import region_frame, region_profile
from plane_optimize import Settings, check_face, optimize, profile
from ui_kit import (C, W, Qt, BLUE, GREY, INK, GREEN, GOLD, Canvas, Combo, Decimal, Integer,
                    label, make_button, note, panel, row)


class _Search(C.QThread):
    progress = C.pyqtSignal(object)

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.result = self.error = None

    def run(self):
        try:
            self.result = optimize(*self.args, progress=self.progress.emit,
                                   cancelled=self.isInterruptionRequested)
        except InterruptedError:
            self.progress.emit(dict(message='已停止，原工程保持不变。'))
        except Exception as exc:
            self.error = str(exc), traceback.format_exc()


class PlaneDialog(W.QDialog):
    def __init__(self, project, parts, index, face, parent=None):
        info = describe(parts[index], face)
        check_face(project, index, face)
        super().__init__(parent)
        self.args = (deepcopy(project), parts, index, face)
        self.info = info
        axes = plane_axes(info['normal'])
        self.contour = ()
        self.last_fit = None
        self.clearance_mm = .2
        self.worker = self.variant = self.open_path = self.saved_path = None
        self.stopping = False
        self.setWindowTitle('RayLab  ·  曲面自动优化')
        bounds = self.screen().availableGeometry()
        self.resize(min(bounds.width() - 30, 1080), min(bounds.height() - 64, 798))
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head, top = panel('header', (16, 10, 16, 10), 12, True)
        top.addWidget(label(f'零件 {index}   /   CAD 面 {face}', 14, INK, 600))
        name = label(parts[index]['name'])
        name.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        name.setToolTip(parts[index]['name'])
        top.addWidget(name, 1)
        top.addWidget(label('C³ 连续曲面', 12, BLUE, 600))
        layout.addWidget(head)
        body = row(0)
        layout.addLayout(body, 1)
        self.editor, left = panel('subbar', (16, 12, 16, 10), 5)
        scroller = W.QScrollArea()
        scroller.setWidgetResizable(True)
        scroller.setWidget(self.editor)
        scroller.setFixedWidth(288)
        body.addWidget(scroller)

        def field(caption, control, target=left):
            line = row(6)
            line.addWidget(label(caption, 12, INK))
            control.setAccessibleName(caption)
            control.setMinimumWidth(96)
            line.addWidget(control, 1)
            target.addLayout(line)
            return control

        def number(caption, default, low=0., high=1000., step=.1, integer=False, target=left):
            box = Integer() if integer else Decimal()
            if not integer:
                box.setDecimals(5)
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setAlignment(Qt.AlignRight)
            box.setValue(default)
            return field(caption, box, target)

        left.addWidget(label('变形范围', 14, INK, 600))
        center = ', '.join(f'{x:.3f}' for x in info['center'])
        left.addWidget(note(f'局部原点 (mm)   {center}'))
        self.region_type = field('区域类型', Combo({'ellipse': '圆形 / 椭圆', 'contour': '自定义轮廓 / 自动避让'}))
        self.edit_button = make_button('', self.edit_contour, kind='sub')
        self.edit_button.setAutoDefault(False)
        left.addWidget(self.edit_button)
        limit = math.floor(info['radius'] * 1e5) / 1e5
        self.radius_row, radius_layout = panel('subbar')
        self.radius = number('长半轴 (mm)', .7 * limit, .00001, limit, target=radius_layout)
        left.addWidget(self.radius_row)
        self.outward = number('最大外凸 (mm)', .6)
        self.inward = number('最大内凹 (mm)', .6)
        self.wall = number('最小轴向壁厚 (mm)', .4)
        self.limits = note('')
        left.addWidget(self.limits)
        left.addSpacing(4)
        left.addWidget(label('中心与形状', 14, INK, 600))
        self.move_center = W.QCheckBox('自动偏心')
        self.elliptical = W.QCheckBox('自动调整轴比和转角')
        switches = row(10)
        for toggle in (self.move_center, self.elliptical):
            toggle.setChecked(True)
            switches.addWidget(toggle)
        left.addLayout(switches)
        self.asymmetric = W.QCheckBox('允许曲面两侧坡度不同')
        self.asymmetric.setChecked(True)
        self.asymmetric.setToolTip('在长、短轴上分别优化倾斜量。即使边界是圆形，也可以生成非轴对称的曲面。')
        left.addWidget(self.asymmetric)
        self.max_offset = number('最大偏心距 (mm)', 2.5)
        self.min_aspect = number('最小短长轴比 (%)', 55., 25., 100., 5.)
        self.max_offset.setToolTip('曲面中心与初始中心的平面距离上限。实际可用范围还取决于边界、间隙与壁厚。')
        self.min_aspect.setToolTip('短轴与长轴的比值下限。自定义轮廓模式下，轴比只影响内部曲面。')
        left.addSpacing(4)
        left.addWidget(label('仿真与筛选', 14, INK, 600))
        self.field = field('目标', Combo({'luminance': '正面亮度均匀', 'grid': '出射屏照度均匀'}))
        self.retention = number('平均值保留率 (%)', 95., .01, 100., 1.)
        self.dark_weight = number('暗区提升权重 (%)', 50., 0., 100., 5.)
        left.addWidget(note('P10 和原平面最暗 10% 分格的均值平分暗区权重，余下权重用于均匀度和变异系数。'))
        self.rounds = number('搜索轮数', 5, 1, 30, 1, True)
        self.rays = number('每色光线 (万条)', 20, 1, 1000, 5, True)
        left.addWidget(note('沿用工程评价区。加密网格后独立复核两次，每次光线数为搜索时的 3 倍。'))
        left.addStretch()
        right, view = panel('body', (14, 12, 14, 10), 7)
        body.addWidget(right, 1)
        self.caption = label('变形区域预览', 14, INK, 600)
        self.caption.setToolTip('面内坐标方向（世界坐标系）\n' +
                                '\n'.join(f'{name} = ({x:.3f}, {y:.3f}, {z:.3f})'
                                          for name, (x, y, z) in zip('UV', axes.T)) +
                                '\n长轴从 U 向 V 旋转为正。')
        view.addWidget(self.caption)
        self.canvas = Canvas()
        self.canvas.figure.set_facecolor('white')
        self.canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        view.addWidget(self.canvas, 1)
        self.summary = W.QGridLayout()
        self.summary.setHorizontalSpacing(8)
        view.addLayout(self.summary)
        self.cells = []
        for i in range(3):
            cells = []
            for j in range(7):
                cell = label('', 12 if i == 0 else 13, GREY if i == 0 else GREEN if i == 2 else INK,
                             600 if i == 2 else 400)
                cell.setAlignment((Qt.AlignRight if j else Qt.AlignLeft) | Qt.AlignVCenter)
                self.summary.addWidget(cell, i, j)
                cells.append(cell)
            self.cells.append(cells)
        self.cells[0][1].setToolTip('均匀度。分格亮度或照度的第 10 百分位与第 90 百分位之比，越大越均匀。')
        self.cells[0][2].setToolTip('分格亮度或照度的第 10 百分位。')
        self.cells[0][3].setToolTip('原平面最暗的 10% 分格。对比时选取同一组分格。')
        self.cells[0][4].setToolTip('分格标准差与均值之比，越小越均匀。')
        self.hint = note('')
        view.addWidget(self.hint)
        foot, buttons = panel('foot', (14, 10, 14, 10), 8, True)
        foot.setStyleSheet('QPushButton#sub:disabled {color:#96a7bc; border-color:transparent; background:transparent;}')
        layout.addWidget(foot)
        self.status = note('就绪')
        self.status.setMinimumHeight(38)
        buttons.addWidget(self.status, 1)
        self.progress = W.QProgressBar()
        self.progress.setFixedSize(92, 7)
        self.progress.setTextVisible(False)
        buttons.addWidget(self.progress)
        self.run_button = make_button('开始优化', self.start, 'run', 'run')
        self.stop_button = make_button('停止', self.stop, kind='sub')
        self.save_button = make_button('另存曲面工程', self.save, 'save', 'sub')
        self.close_button = make_button('关闭', self.reject, kind='sub')
        for button in (self.run_button, self.stop_button, self.save_button, self.close_button):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        self.stop_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.region_type.currentIndexChanged.connect(self.reset)
        self.field.currentIndexChanged.connect(self.reset)
        self.elliptical.toggled.connect(self.reset)
        self.move_center.toggled.connect(self.reset)
        self.asymmetric.toggled.connect(self.reset)
        for control in self.editor.findChildren(W.QAbstractSpinBox):
            control.valueChanged.connect(self.reset)
        self.reset()

    def validate_contour(self, points):
        _, parts, i, face = self.args
        return check_contour(parts[i], face, points)

    def set_contour(self, points):
        self.contour = tuple(map(tuple, self.validate_contour(points).tolist()))
        self.last_fit = None
        if self.region_type.currentData() == 'contour':
            self.reset()
        else:
            self.region_type.setCurrentIndex(self.region_type.findData('contour'))

    def current_fit(self):
        if self.last_fit and all(self.last_fit[0][k] == getattr(self, k).value()
                                 for k in ('outward', 'inward', 'wall')):
            return self.last_fit
        return None

    def create_contour_dialog(self):
        from contour_dialog import ContourDialog
        _, parts, index, face = self.args
        params = dict(parts=parts, index=index, face=face, outward=self.outward.value(),
                      inward=self.inward.value(), wall=self.wall.value())
        return ContourDialog(self.info, self.contour, self, validate=self.validate_contour, fit_params=params,
                             last_fit=self.current_fit(), clearance=self.clearance_mm)

    def edit_contour(self):
        dialog = self.create_contour_dialog()
        try:
            if dialog.exec_() == W.QDialog.Accepted:
                self.contour = dialog.contour
                self.clearance_mm = dialog.clearance.value()
                self.last_fit = dialog.current_fit()
                self.reset()
        finally:
            dialog.deleteLater()

    def settings(self):
        contour = self.contour if self.region_type.currentData() == 'contour' else ()
        if self.region_type.currentData() == 'contour' and not contour:
            raise ValueError('请先绘制、导入或自动拟合闭合轮廓。')
        return Settings(radius=self.radius.value(), outward=self.outward.value(),
                        inward=self.inward.value(), wall=self.wall.value(),
                        field=self.field.currentData(), retention=self.retention.value() / 100,
                        rounds=self.rounds.value(), rays=self.rays.value() * 10000,
                        move_center=self.move_center.isChecked(), max_offset=self.max_offset.value(),
                        elliptical=self.elliptical.isChecked(), min_aspect=self.min_aspect.value() / 100,
                        asymmetric=self.asymmetric.isChecked(),
                        dark_weight=self.dark_weight.value() / 100, contour=contour)

    def reset(self):
        self.variant = self.saved_path = None
        self.status.setToolTip('')
        self.save_button.setEnabled(False)
        self.save_button.setText('另存曲面工程')
        self.progress.setValue(0)
        custom = self.region_type.currentData() == 'contour'
        ready = not custom or bool(self.contour)
        self.run_button.setEnabled(ready)
        self.status.setText('就绪' if ready else '请先绘制、导入或自动拟合轮廓。')
        self.edit_button.setVisible(custom)
        self.edit_button.setText(f'编辑 / 避让 / 导出（{len(self.contour)} 点）…'
                                 if self.contour else '绘制 / 导入 / 自动避让…')
        self.radius_row.setVisible(not custom)
        self.max_offset.setEnabled(self.move_center.isChecked())
        self.min_aspect.setEnabled(self.elliptical.isChecked())
        self.unit = 'lx' if self.field.currentData() == 'grid' else 'cd/m²'
        self.table_row(0, ('方案', 'P10/P90', 'P10', '暗区均值', '变异系数', '平均值', '保留率'))
        self.table_row(1, ('原平面', '—', '—', '—', '—', '—', '—'))
        self.table_row(2, ('候选曲面', '—', '—', '—', '—', '—', '—'))
        self.caption.setText('变形区域预览   /   面内坐标 U、V')
        self.limits.setText('自定义轮廓固定。自动偏心、轴比和转角仅作用于轮廓内的曲面。' if custom else
                            f'初始中心的最大半径为 {self.radius.maximum():g} mm。外凸或内凹设为 0 可禁止该方向变形。')
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_axes([.13, .14, .82, .8])
        self.draw_face(ax)
        radius = self.radius.value()
        origin = (0., 0.)
        if custom and self.contour:
            origin = region_frame(self.contour)[0]
            hints = ['蓝色区域为固定轮廓，偏移以轮廓包围盒中心为原点']
            if self.current_fit():
                area = self.last_fit[0]['area_mm2']
                self.limits.setText(f'已拟合 {area:.5g} mm²，避让间距 {self.clearance_mm:g} mm。偏心及转角只影响内部曲面。')
            elif self.last_fit:
                self.limits.setText('行程或壁厚已更改。当前轮廓仍固定，请重新拟合以确认避让间距。')
        elif custom:
            hints = ['点击“绘制 / 导入 / 自动避让…”指定范围，自动拟合会采用当前外凸、内凹和壁厚设置']
        else:
            hints = ['蓝色圆为初始范围']
        if not custom and self.elliptical.isChecked() and self.min_aspect.value() < 100:
            ax.add_patch(Ellipse((0, 0), 2 * radius, 2 * radius * self.min_aspect.value() / 100,
                                 fill=False, edgecolor=BLUE, linestyle='--', zorder=4))
            hints.append('蓝色虚线表示最小轴比')
        if ready and self.move_center.isChecked() and 0 < self.max_offset.value() <= np.linalg.norm(
                self.info['outline'], axis=2).max():
            ax.add_patch(Circle(origin, self.max_offset.value(), fill=False, edgecolor=GOLD, linestyle=':', zorder=4))
            hints.append('橙色点线表示偏心距上限')
        self.hint.setText('，'.join(hints) + '。搜索时还会检查面边界、间隙与壁厚。')
        ax.set_xlabel('U (mm)', fontsize=8, labelpad=1)
        ax.set_ylabel('V (mm)', fontsize=8, labelpad=1)
        ax.tick_params(labelsize=8, colors=GREY)
        self.canvas.draw_idle()

    def draw_face(self, ax, offset=(0., 0.), aspect=1., angle=0.):
        ax.add_collection(LineCollection(self.info['outline'], colors='#8095ad', linewidths=1.15))
        origin = np.zeros(2)
        if self.region_type.currentData() == 'contour':
            if self.contour:
                origin = region_frame(self.contour)[0]
                ax.add_patch(Polygon(self.contour, closed=True, facecolor='#deedff', edgecolor=BLUE, zorder=3))
        else:
            radius = self.radius.value()
            ax.add_patch(Ellipse(offset, 2 * radius, 2 * radius * aspect, angle=angle,
                                 facecolor='#deedff', edgecolor=BLUE, zorder=3))
        ax.plot(*origin, '+', color=GREY, zorder=4)
        if any(offset):
            ax.plot(*(origin + offset), '.', color=BLUE, markersize=5, zorder=4)
        ax.set_aspect('equal')
        ax.autoscale_view()
        ax.set_autoscale_on(False)

    def table_row(self, i, values):
        for cell, value in zip(self.cells[i], values):
            cell.setText(value)

    def start(self):
        if self.worker is not None or not self.run_button.isEnabled():
            return
        self.reset()
        self.stopping = False
        self.editor.setEnabled(False)
        self.run_button.setEnabled(False)
        self.close_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.worker = _Search((*self.args, self.settings()))
        self.worker.progress.connect(self.show_progress)
        self.worker.finished.connect(self.finish)
        self.worker.start()

    def show_progress(self, event):
        if self.stopping:
            return
        self.status.setText(event['message'])
        if 'total' in event:
            self.progress.setMaximum(event['total'])
            self.progress.setValue(event['total'] if event.get('finished') else event['done'])
        if 'limits' in event:
            out, inward = event['limits']
            self.limits.setText(f'间隙及壁厚检查后，外凸上限 {out:.4g} mm，内凹上限 {inward:.4g} mm。')
        if 'original' in event:
            self.original = event['original']
            self.base = event['base']
        if 'best' not in event:
            return
        self.caption.setText(('独立复核' if event.get('finished') else '搜索预览') +
                             f'   /   A 原平面    B 候选曲面    ·    共用色标 ({self.unit})')
        for i, name, stats in ((1, '原平面', self.base), (2, '候选曲面', event['metrics'])):
            self.table_row(i, (name, f"{stats['uniformity']:.2%}", f"{stats['p10']:.5g}",
                               f"{stats['dark_mean']:.5g}", f"{stats['cv']:.2%}",
                               f"{stats['mean']:.5g}", f"{stats['mean']/self.base['mean']:.2%}"))
        fig = self.canvas.figure
        fig.clear()
        vmax = max(self.original.max(), event['best'].max(), 1e-12)
        width = self.args[0]['width']
        for j, image in enumerate((self.original, event['best'])):
            ax = fig.add_axes([.058 + j * .425, .423, .39, .52])
            im = ax.imshow(image, cmap='inferno', vmin=0, vmax=vmax,
                           interpolation='nearest', origin='lower', extent=[-width/2, width/2]*2)
            ax.set_title(('A', 'B')[j], fontsize=9, color=INK)
            ax.tick_params(labelsize=7, colors=GREY, length=2, pad=2)
        cb = fig.colorbar(im, cax=fig.add_axes([.89, .45, .014, .48]))
        cb.ax.tick_params(labelsize=7, colors=GREY, length=2)
        shape = event['shape']
        du, dv = shape['offset']
        radius = self.radius.value()
        region = fig.add_axes([.025, .035, .25, .288])
        self.draw_face(region, (du, dv), shape['aspect'], shape['angle'])
        region.set_axis_off()
        p = fig.add_axes([.39, .09, .55, .22])
        if self.region_type.currentData() == 'contour':
            r, z = region_profile(self.contour, shape, event['coefficients'])
            short_r, short_z = region_profile(self.contour, shape, event['coefficients'], minor=True)
            geometry = f'轮廓 {len(self.contour)} 点   ·   轴比 {shape["aspect"]:.1%}'
        else:
            r, z = profile(radius, event['coefficients'])
            short_r, short_z = profile(radius * shape['aspect'], event['coefficients'], minor=True)
            geometry = f'半轴 {radius:.3f} × {radius * shape["aspect"]:.3f} mm'
        p.axhline(0, color=GREY, ls='--', lw=.8)
        p.plot(r, z, color=BLUE, lw=1.7)
        p.fill_between(r, 0, z, color=BLUE, alpha=.12)
        p.plot(short_r, short_z, color=GOLD, lw=1.3, ls='--')
        p.set_ylabel('mm', fontsize=8, color=GREY)
        p.tick_params(labelsize=8, colors=GREY)
        self.hint.setText(
            f'偏移 (U, V)  ({du:+.3f}, {dv:+.3f}) mm   ·   {geometry}'
            f'   ·   转角 {shape["angle"]:.1f}°\n'
            f'剖面（mm）沿长轴为蓝色实线，沿短轴为橙色虚线。中心法向位移 {z[len(z)//2]:+.4f} mm。')
        self.canvas.draw_idle()

    def stop(self):
        if self.worker is not None:
            self.stopping = True
            self.worker.requestInterruption()
            self.stop_button.setEnabled(False)
            self.status.setText('正在停止，等待当前追迹结束…')

    def finish(self):
        job, self.worker = self.worker, None
        job.deleteLater()
        self.editor.setEnabled(True)
        self.close_button.setEnabled(True)
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        if self.stopping:
            self.status.setText('已停止，原工程保持不变。')
            return
        if job.error:
            self.status.setText('优化未完成，原工程保持不变。')
            message = W.QMessageBox(W.QMessageBox.Warning, '无法完成优化', job.error[0], W.QMessageBox.Ok, self)
            message.setDetailedText(job.error[1])
            message.exec_()
        elif job.result:
            self.variant = job.result
            if self.region_type.currentData() == 'contour' and self.current_fit():
                self.variant[2]['contour_fit'] = self.last_fit[0]
            self.save_button.setEnabled(True)

    def save(self):
        if self.saved_path:
            self.open_path = self.saved_path
            self.accept()
            return
        folder = W.QFileDialog.getExistingDirectory(self, '选择保存位置，将自动创建独立子目录', str(DIALOG_DIR))
        if folder:
            try:
                self.saved_path = save_variant(folder, *self.variant)
            except Exception as exc:
                W.QMessageBox.warning(self, '保存失败', str(exc))
                return
            self.save_button.setText('打开新工程')
            self.status.setText(f'已保存    {self.saved_path.parent.name}')
            self.status.setToolTip(str(self.saved_path))

    def reject(self):
        if self.worker is not None:
            self.stop()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.stop()
            event.ignore()
        else:
            super().closeEvent(event)
