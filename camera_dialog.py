"""Finite entrance-pupil setup and per-emitter audit for the assembly workspace."""

from ui_kit import (
    C,
    W,
    Qt,
    Decimal,
    BLUE,
    GREY,
    INK,
    GOLD,
    row,
    label,
    divider,
    note,
    make_button,
    Combo,
    icon,
)
from camera_model import camera, sensor
from assembly_plot import axes_of


class CameraDialog(W.QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle('观察设置   ·   RayLab')
        self.setWindowIcon(icon('target'))
        self.setMinimumWidth(525)
        self.resize(555, 535)
        box = W.QVBoxLayout(self)
        box.setContentsMargins(22, 18, 22, 17)
        box.setSpacing(10)
        h = row()
        h.addWidget(label('正面亮度测量', 17, INK, 600))
        h.addStretch()
        h.addWidget(
            label(f"参考面   {project['width']:g} × {project['width']:g} mm   /   {project['pixels']} px", 12)
        )
        box.addLayout(h)
        base = camera(project)
        u, v = axes_of(project)
        self.mode = Combo(
            {'cone': '平行视锥    ·    各像素观察方向相同', 'pupil': '有限入瞳    ·    相机对焦接收面'}
        )
        self.mode.setCurrentIndex(int(base['enabled']))
        box.addWidget(self.mode)
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        self.fields = {}
        self.labels = {}
        for k, (key, title, unit, start, lower, upper) in enumerate(
            [
                ('angle', '视锥半角', '°', project['angle'], 0.000001, 90.0),
                ('distance', '入瞳到接收面的距离', 'mm', base['distance'], 0.001, 1e7),
                ('diameter', '入瞳直径', 'mm', base['diameter'], 0.001, 1e7),
                ('u', '横向偏移   /   ' + u, 'mm', base['u'], -1e7, 1e7),
                ('v', '纵向偏移   /   ' + v, 'mm', base['v'], -1e7, 1e7),
                ('focal', '等效焦距', 'mm', base['focal'], 0.001, 1e7),
            ]
        ):
            field = Decimal()
            field.setDecimals(8)
            field.setLocale(C.QLocale.c())
            field.setRange(lower, upper)
            field.setSingleStep(0.5)
            field.setValue(start)
            field.setAlignment(Qt.AlignRight)
            field.setAccessibleName(title)
            self.fields[key] = field
            self.labels[key] = label(title, 13, INK)
            grid.addWidget(self.labels[key], k, 0)
            grid.addWidget(field, k, 1)
            grid.addWidget(label(unit), k, 2)
            field.valueChanged.connect(self.refresh)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 4)
        box.addLayout(grid)
        box.addWidget(divider())
        self.live = label('', 13, BLUE, 600)
        self.live.setMinimumHeight(46)
        box.addWidget(self.live)
        self.hint = note('', True)
        self.hint.setMinimumHeight(62)
        box.addWidget(self.hint)
        foot = row()
        foot.addWidget(make_button('回到中心', self.center, kind='sub'))
        foot.addStretch()
        foot.addWidget(make_button('取消', self.reject, kind='sub'))
        self.ok = make_button('应用设置', self.accept, 'check', 'run')
        foot.addWidget(self.ok)
        box.addLayout(foot)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def center(self):
        for field in ('u', 'v'):
            self.fields[field].setValue(0)

    def values(self):
        fields = {key: field.value() for key, field in self.fields.items()}
        return dict(angle=fields.pop('angle'), camera=dict(enabled=self.mode.currentIndex() == 1, **fields))

    def refresh(self, *_):
        cfg = {**self.project, **self.values()}
        active = cfg['camera']['enabled']
        for key, field in self.fields.items():
            enabled = (key != 'angle') == active
            field.setEnabled(enabled)
            self.labels[key].setEnabled(enabled)
        try:
            s = sensor(cfg)
        except ValueError as e:
            if not active:
                # Allow returning to the cone even from an unfinished camera edit.
                for key, value in camera(self.project).items():
                    if key in self.fields and key != 'angle':
                        self.fields[key].blockSignals(True)
                        self.fields[key].setValue(value)
                        self.fields[key].blockSignals(False)
                return self.refresh()
            self.ok.setEnabled(False)
            self.live.setText('请检查输入')
            self.hint.setText(str(e))
            return
        self.ok.setEnabled(True)
        if not active:
            self.live.setText(
                f"平行观察    /    {cfg['axis']}    ·    全视角 {2*cfg['angle']:g}°\n亮度按统一的投影立体角计算。"
            )
            self.hint.setText(
                '适合与旧工程或固定观察半角的方案比较。半角越小，达到相同统计精度所需的光线越多。'
            )
        else:
            self.live.setText(
                f"名义 F/{s['nominal_f_number']:.3g}    ·    轴上半角 {s['on_axis_half_angle_deg']:.3g}°    ·    像距 {s['image_distance_mm']:.4g} mm\n"
                f"像面宽度 {s['sensor_width_mm']:.4g} mm    /    每像素 {s['image_pixel_mm']*1000:.4g} μm"
            )
            self.hint.setText(
                '接收面外按无遮挡空气传播，逐像素按圆形入瞳归一化。焦距用于估算薄透镜像面尺寸。未模拟镜头像差和景深。小入瞳建议做收敛检验。'
            )


def audit(parent):
    result = parent.result
    if result is None or parent.cfg != parent.project:
        return
    dialog = W.QDialog(parent)
    dialog.setWindowTitle('逐灯光通量核算   ·   RayLab')
    dialog.resize(820, 435)
    layout = W.QVBoxLayout(dialog)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(12)
    layout.addWidget(
        label(
            f"发射合计   {result['emitted']:.6g} lm     /     {result['total_rays']:,} 条光线", 16, INK, 600
        )
    )
    table = W.QTableWidget(len(result['source_budget']), 7)
    table.setHorizontalHeaderLabels(['灯号', '通道', '发射', '接收', '逸出', '吸收', '未解算'])
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    table.verticalHeader().hide()
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    for i, (lamp, ch, *budget) in enumerate(result['source_budget']):
        for j, txt in enumerate([f'LED {int(lamp)+1}', 'RGB'[int(ch)], *[f'{v:.6g}' for v in budget]]):
            cell = W.QTableWidgetItem(txt)
            cell.setTextAlignment(Qt.AlignCenter)
            table.setItem(i, j, cell)
    layout.addWidget(table)
    layout.addWidget(
        note('单位均为 lm。接收列包含整个接收面上的所有入射方向。逐灯明细随“仿真统计与设置”一起导出。')
    )
    layout.addWidget(make_button('关闭', dialog.accept, kind='sub'), 0, Qt.AlignRight)
    dialog.exec_()
    dialog.deleteLater()
