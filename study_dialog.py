"""Interactive grid optimization and Monte Carlo convergence, using assembly.simulate."""

from copy import deepcopy
from pathlib import Path
from threading import Event
import traceback

import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

import adaptive_trace as adaptive
from engineering_study import (
    LIMITATION,
    candidate_project,
    export_study,
    parameters,
    run_convergence,
    run_scan,
)
from ui_kit import (
    C,
    G,
    W,
    Qt,
    STYLE,
    Decimal,
    Integer,
    Combo,
    Canvas,
    INK,
    BLUE,
    GREY,
    GOLD,
    GREEN,
    LINE,
    label,
    row,
    panel,
    note,
    bar,
    icon,
    make_button,
)


def _number(value, lo, hi, integer=False, step=1.0):
    field = Integer() if integer else Decimal()
    if not integer:
        field.setDecimals(8)
    field.setLocale(C.QLocale.c())
    field.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
    field.setRange(lo, hi)
    field.setSingleStep(int(step) if integer else step)
    field.setValue(value)
    field.setMinimumWidth(55)
    field.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
    field.setAlignment(Qt.AlignRight)
    return field


def _field(layout, name, control):
    line = row(7)
    line.addWidget(label(name, 12, INK))
    line.addWidget(control, 1)
    control.setAccessibleName(name)
    layout.addLayout(line)
    return control


def _button(*args):
    btn = make_button(*args)
    btn.setAutoDefault(False)
    return btn


class _Axis(W.QWidget):
    def __init__(self, catalog, optional=False):
        super().__init__()
        self.catalog = catalog
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        options = {'': '不启用第二个变量'} if optional else {}
        options.update({k: v['title'] for k, v in catalog.items()})
        self.choice = _field(layout, '变量 B' if optional else '变量 A', Combo(options))
        self.choice.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.choice.setMinimumContentsLength(10)
        self.choice.view().setMinimumWidth(295)
        self.inputs, v = panel(space=4)
        layout.addWidget(self.inputs)
        self.current = label('', 12)
        v.addWidget(self.current)
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(2)
        self.start = _number(0.0, -1e6, 1e6)
        self.end = _number(1.0, -1e6, 1e6)
        self.count = _number(4 if optional else 5, 2, 61, True)
        for j, (name, editor) in enumerate(zip(('起点', '终点', '点数'), (self.start, self.end, self.count))):
            grid.addWidget(label(name, 12), 0, j)
            grid.addWidget(editor, 1, j)
            grid.setColumnStretch(j, 1 if j == 2 else 2)
            editor.setAccessibleName(name)
        v.addLayout(grid)
        self.choice.currentIndexChanged.connect(self.sync)
        self.sync()

    def sync(self):
        key = self.choice.currentData()
        self.inputs.setVisible(bool(key))
        if not key:
            return
        spec = self.catalog[key]
        self.current.setText(f"当前 {spec['current']:g}     可设范围 {spec['lower']:g} 至 {spec['upper']:g}")
        for field, value in [(self.start, spec['start']), (self.end, spec['end'])]:
            field.setRange(spec['lower'], spec['upper'])
            field.setValue(value)
            field.setSingleStep((spec['end'] - spec['start']) / 10.0)

    def samples(self):
        return np.linspace(self.start.value(), self.end.value(), self.count.value()).tolist()


class _Worker(C.QThread):
    row_ready = C.pyqtSignal(object)

    def __init__(self, function, project, settings):
        super().__init__()
        self.function = function
        self.project = deepcopy(project)
        self.settings = settings
        self.result = self.error = None
        self.stop_requested = Event()

    def run(self):
        try:
            self.result = self.function(
                self.project,
                **self.settings,
                on_row=self.row_ready.emit,
                cancelled=self.stop_requested.is_set,
            )
        except Exception as exc:
            self.error = (str(exc), traceback.format_exc())


class _Page(W.QWidget):
    def __init__(self, dialog, scan):
        super().__init__()
        self.dialog = dialog
        self.project = dialog.project
        self.scan = scan
        self.study = None
        self.rows = []
        self.settings = {}
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.editor = W.QScrollArea()
        self.editor.setWidgetResizable(True)
        self.editor.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.editor.setFixedWidth(327)
        box, v = panel('body', (12, 12, 12, 10), 8)
        self.editor.setWidget(box)
        layout.addWidget(self.editor)
        line = W.QFrame()
        line.setObjectName('rule')
        line.setFixedWidth(1)
        layout.addWidget(line)
        if scan:
            self.scan_panel(v)
        else:
            self.convergence_panel(v)
        v.addStretch()
        self.count_note = note('')
        v.addWidget(self.count_note)
        self.run_button = _button('开始扫描并择优' if scan else '开始收敛检查', self.start, 'run', 'run')
        v.addWidget(self.run_button)
        self.tally()
        for edit in box.findChildren(W.QAbstractSpinBox):
            edit.valueChanged.connect(self.tally)
        for combo in box.findChildren(Combo):
            combo.currentIndexChanged.connect(self.tally)

        main, results = panel()
        layout.addWidget(main, 1)
        head, r = bar('候选方案' if scan else '批次记录', 'bars')
        self.export_csv = _button('导出 CSV', lambda: self.export('csv'), 'export', 'sub')
        self.export_json = _button('导出 JSON', lambda: self.export('json'), 'export', 'sub')
        self.export_json.setToolTip('包含运行参数、种子、原始工程和各行结果，可按配置复算')
        r.addWidget(self.export_csv)
        r.addWidget(self.export_json)
        results.addWidget(head)

        self.summary = label('等待运行', 13, INK, 600)
        self.summary.setWordWrap(True)
        self.summary.setContentsMargins(10, 8, 10, 6)
        results.addWidget(self.summary)
        self.chart = Canvas()
        self.chart.setMinimumHeight(110)
        self.chart.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.chart.mpl_connect('button_press_event', self.plot_click)
        self.guidance = note(
            '扫描按均匀度 U = P10 / P90 择优。每个网格点只计算一次，建议用独立批次复核候选方案。'
            if scan
            else '每批采用不同的随机种子。合并各批亮度网格后，重新计算均匀度和平均亮度。'
        )
        self.guidance.setContentsMargins(16, 10, 16, 10)
        self.chart_stack = W.QStackedWidget()
        self.chart_stack.addWidget(self.guidance)
        self.chart_stack.addWidget(self.chart)
        self.chart_stack.setMinimumHeight(125)
        self.table = W.QTableWidget()
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(72)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.table.setHorizontalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.table.itemSelectionChanged.connect(self.selected)
        self.table.setMinimumHeight(105)
        self.set_columns([])
        splitter = W.QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(4)
        splitter.addWidget(self.chart_stack)
        splitter.addWidget(self.table)
        splitter.setSizes([215, 245])
        results.addWidget(splitter, 1)
        self.detail = note('选择已完成的行查看详情。')
        self.detail.setContentsMargins(10, 6, 10, 5)
        results.addWidget(self.detail)
        footer, foot = panel('foot', (10, 7, 10, 7), 8, True)
        if scan:
            self.restore_rays = W.QCheckBox('应用时保留工程光线数')
            self.restore_rays.setChecked(True)
            self.restore_rays.setToolTip('取消勾选后，使用本次扫描光线数复算选中方案。')
            self.best_button = _button('定位最优', self.select_best, 'pin', 'sub')
            self.apply_button = _button('应用选中方案', self.apply, 'check', 'run')
            foot.addWidget(self.restore_rays)
            foot.addStretch()
            foot.addWidget(self.best_button)
            foot.addWidget(self.apply_button)
        else:
            foot.addWidget(note(LIMITATION))
        results.addWidget(footer)
        self.chart_timer = C.QTimer(self)
        self.chart_timer.setSingleShot(True)
        self.chart_timer.timeout.connect(self.redraw)
        self.refresh_actions()

    def scan_panel(self, v):
        v.addWidget(label('等间距参数网格', 13, INK, 600))
        catalog = parameters(self.project)
        self.axes = [_Axis(catalog), _Axis(catalog, True)]
        for axis in self.axes:
            v.addWidget(axis)
        v.addWidget(label('筛选条件', 13, INK, 600))
        self.floor = _field(v, '平均亮度下限 (cd/m²)', _number(0, 0, 1e12, step=10))
        self.center_limit = _field(v, '中心偏差上限 (%)', _number(0, 0, 1000, step=1))
        self.center_limit.setToolTip(
            '中心平均亮度相对外圈的偏差绝对值。填 0 关闭，填 10 接受中心与外圈亮度比在 0.9 到 1.1 之间。'
        )
        self.rays = _field(
            v, '每点每通道光线数', _number(min(self.project['rays'], 400000), 1, 100000000, True, 50000)
        )
        v.addWidget(
            note(
                '中心偏差为 |中心亮度 / 外圈亮度 − 1|，填 0 关闭。按 U = P10 / P90 择优，建议用独立批次复核。'
            )
        )
        if (self.project.get('camera') or {}).get('enabled'):
            v.addWidget(note('已启用相机入瞳，观察半角不参与扫描。'))
        if any(m.get('spectral') for m in self.project['materials']):
            v.addWidget(note('分色设置优先。共用参数只影响未单独设置该值的通道。'))

    def convergence_panel(self, v):
        values = {**adaptive.DEFAULTS, **self.project}
        v.addWidget(label('追加光线', 13, INK, 600))
        self.rays = _field(v, '每批每灯每色', _number(values['auto_batch'], 1, 100000000, True, 50000))
        self.minimum = _field(v, '最少批次', _number(values['auto_min'], 3, 1000, True))
        self.maximum = _field(v, '最多批次', _number(values['auto_max'], 3, 1000, True))
        v.addWidget(label('自动停止条件', 13, INK, 600))
        self.measure = _field(v, '误差口径', Combo({'interval95':'约 95% 区间半宽','se':'单个标准误'}))
        self.u_tol = _field(v, 'U 目标 (百分点)', _number(values['auto_uniformity'], .0001, 100., step=.1))
        self.mean_tol = _field(v, '亮度相对目标 (%)', _number(values['auto_brightness'], .0001,100.,step=.1))
        self.explain = note('')
        v.addWidget(self.explain)
        self.use_for_f5 = _button('将自动收敛设置应用于 F5', self.enable_auto, 'check','sub')
        v.addWidget(self.use_for_f5)
        self.measure.currentIndexChanged.connect(self.change_measure)
        self.change_measure()

    def change_measure(self):
        interval = self.measure.currentData() == 'interval95'
        self.minimum.setMinimum(6 if interval else 3)
        self.maximum.setMinimum(6 if interval else 3)
        self.use_for_f5.setVisible(interval)
        self.explain.setText(
            '两项误差需连续两批达标，至少两个面元，P10 > 0。' +
            ('阴影表示约 95% 区间。采用逐批剔除与批次重采样中较大的标准误，并检查分半漂移和半差。仅估计采样不确定性。'
             if interval else '阴影表示一个逐批剔除标准误。'))

    def enable_auto(self):
        if self.dialog.worker is not None:
            return
        cfg = dict(self.project, auto_mode='adaptive', auto_batch=self.rays.value(),
                   auto_min=self.minimum.value(), auto_max=self.maximum.value(),
                   auto_uniformity=self.u_tol.value(), auto_brightness=self.mean_tol.value())
        try:
            adaptive.settings(cfg)
        except ValueError as exc:
            W.QMessageBox.warning(self, '输入检查', str(exc))
            return
        self.dialog.selected_project = cfg
        self.dialog.accept()

    def tally(self):
        if self.scan:
            self.count = int(np.prod([a.count.value() for a in self.axes if a.choice.currentData()]))
            title = f'{self.count:,} 个方案'
        else:
            self.count = self.maximum.value()
            title = f'最多 {self.count:,} 批'
        self.count_note.setText(f'{title}   /   单灯每色合计 {self.count * self.rays.value():,} 条光线')
        if self.study and self.dialog.worker is None:
            self.dialog.sync_status()

    def arguments(self):
        if self.scan:
            axes = {}
            for ctrl in self.axes:
                key = ctrl.choice.currentData()
                if key:
                    if key in axes:
                        raise ValueError('请为 A 和 B 选择不同变量')
                    if ctrl.start.value() == ctrl.end.value():
                        raise ValueError('起点与终点须不同')
                    axes[key] = ctrl.samples()
            return dict(
                axes=axes,
                rays=self.rays.value(),
                min_mean=self.floor.value(),
                max_center_error=self.center_limit.value() / 100.0,
            )
        if self.minimum.value() > self.maximum.value():
            raise ValueError('最少批次不得超过最多批次')
        return dict(
            uncertainty=self.measure.currentData(),
            batch_rays=self.rays.value(),
            min_batches=self.minimum.value(),
            max_batches=self.maximum.value(),
            u_tol=self.u_tol.value() / 100,
            mean_rel_tol=self.mean_tol.value() / 100,
        )

    def set_columns(self, variables):
        if self.scan:
            cols = ['序号'] + ['变量 ' + x for x in 'AB'[: max(1, len(variables))]]
            cols += ['均匀度 U', '平均亮度', 'CV', '筛选', '耗时 (s)']
        else:
            interval = self.settings.get('uncertainty','interval95') == 'interval95'
            cols = ['批次', '每色累计', '均匀度 U', 'U 半宽' if interval else 'U 标准误',
                    '平均亮度', '亮度半宽' if interval else '相对标准误', '状态']
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        hints = {
            '平均亮度': '评价区平均亮度，单位 cd/m²',
            'U 半宽': '均匀度约 95% 区间的半宽，单位为百分点',
            '亮度半宽': '平均亮度约 95% 区间的相对半宽',
            'U 标准误': '均匀度标准误，单位为百分点',
            '相对标准误': '平均亮度标准误 / 平均亮度',
            '每色累计': '每灯每点亮通道累计的光线数，全部光线数见下方详情',
            '均匀度 U': '亮度分块的第 10 百分位数 / 第 90 百分位数',
            'CV': '亮度分块变异系数',
        }
        self.var_names = {key: info['title'] for key, info in parameters(self.project).items()}
        for i, name in enumerate(variables):
            hints[cols[i + 1]] = self.var_names[name]
        for j, text in enumerate(cols):
            self.table.horizontalHeaderItem(j).setToolTip(hints.get(text, text))

    def start(self):
        if self.dialog.worker:
            return
        try:
            settings = self.arguments()
        except ValueError as exc:
            W.QMessageBox.warning(self, '输入检查', str(exc))
            return
        self.chart_timer.stop()
        self.rows = []
        self.study = None
        self.settings = settings
        self.table.setRowCount(0)
        self.set_columns(list(settings.get('axes', {})))
        self.chart_stack.setCurrentIndex(0)
        self.summary.setText('正在计算首个方案…' if self.scan else '正在计算首批光线…')
        self.detail.setText('可随时停止，保留已完成的记录。')
        self.dialog.launch(self, run_scan if self.scan else run_convergence, settings)

    def append(self, record):
        self.rows.append(record)
        r = record
        row_id = len(self.rows) - 1
        if self.scan:
            data = [
                str(row_id + 1),
                *[f'{v:.7g}' for v in r['params'].values()],
                f"{r['uniformity']:.2%}",
                f"{r['mean']:,.2f}",
                f"{r['cv']:.2%}",
                '达标' if r['feasible'] else '未达标',
                f"{r['seconds']:.3f}",
            ]
            best = self._best()
            self.summary.setText(self._summary(best))
        else:
            interval = self.settings['uncertainty']=='interval95'
            half = r['u_half95'] if interval else r['u_se']
            rel = r['mean_rel_half95'] if interval else r['mean_rel_se']
            u_se = '—' if half is None else f"{100*half:.3f}"
            mean_rel = '—' if rel is None else f"{rel:.3%}"
            data = [
                str(r['batch']),
                f"{r['cumulative_rays']:,}",
                f"{r['uniformity']:.2%}",
                u_se,
                f"{r['mean']:,.2f}",
                mean_rel,
                '已收敛' if r['converged'] else '达标' if r['passes'] else '观察中',
            ]
            self.summary.setText(
                f"合并 {r['batch']} 批    {adaptive.summary(r)}（约 95%）    平均亮度 {r['mean']:,.2f} cd/m²"
            )
        self.table.insertRow(row_id)
        for j, value in enumerate(data):
            item = W.QTableWidgetItem(value)
            item.setTextAlignment(Qt.AlignCenter)
            item.setToolTip(record['warning'] or value)
            if value in ('达标', '已收敛', '未达标'):
                item.setForeground(G.QColor(GOLD if value == '未达标' else GREEN))
            self.table.setItem(row_id, j, item)
        self.table.selectRow(row_id)
        self.table.scrollToBottom()
        self.dialog.progress.setValue(row_id + 1)
        if not self.dialog.worker.stop_requested.is_set():
            self.dialog.status.setText(f'已完成 {row_id+1} / {self.count}')
        if not self.chart_timer.isActive():
            self.chart_timer.start(220)

    def _best(self):
        return max(
            (r for r in self.rows if r['feasible']), key=lambda r: (r['uniformity'], r['mean']), default=None
        )

    def _summary(self, best):
        if best is None:
            return '已算方案中暂无满足筛选条件的有效结果'
        return (
            f"已算最优  #{best['index']+1}     U {best['uniformity']:.2%}     "
            f"平均亮度 {best['mean']:,.2f} cd/m²"
        )

    def redraw(self):
        if not self.rows:
            return
        self.chart_stack.setCurrentIndex(1)
        fig = self.chart.figure
        fig.clear()
        ax = fig.add_axes([0.125, 0.235, 0.755, 0.64])
        self.plot = ax
        xs = np.arange(1, len(self.rows) + 1)
        axis_keys = list(self.settings.get('axes', {}))
        u = np.array([r['uniformity'] for r in self.rows])
        x_label = 'Batch'
        ax.set_ylabel('U', color=BLUE, rotation=0, fontsize=9)
        if len(axis_keys) == 2:
            a, b = axis_keys
            params = [r['params'] for r in self.rows]
            x = [p[a] for p in params]
            y = [p[b] for p in params]
            ax.set_ylabel('B', color=GREY, rotation=0, fontsize=9)
            x_label = 'A'
            best = self._best()
            filled = ax.scatter(x, y, c=u, cmap='viridis', s=65, marker='s', vmin=0, vmax=1)
            bad = [i for i, r in enumerate(self.rows) if not r['feasible']]
            if bad:
                ax.scatter(np.array(x)[bad], np.array(y)[bad], c='white', marker='x', s=31, lw=1.0)
            if best:
                k = best['index']
                ax.scatter(x[k], y[k], s=135, facecolors='none', edgecolors='#d38a0a', lw=1.9)
            cb = fig.colorbar(filled, cax=ax.inset_axes([1.035, 0, 0.024, 1]))
            cb.ax.tick_params(labelsize=7, colors=GREY)
            cb.ax.set_title('U', fontsize=8, color=INK)
            ax.margins(0.08, 0.15)
        else:
            if self.scan:
                xs = np.array([r['params'][axis_keys[0]] for r in self.rows])
                x_label = 'A'
            ax.plot(xs, u, color=BLUE, lw=1.6, marker='o', ms=4)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            if self.scan:
                bad = [i for i, r in enumerate(self.rows) if not r['feasible']]
                if bad:
                    ax.scatter(xs[bad], u[bad], color=GOLD, marker='x', zorder=4)
            else:
                key = 'u_half95' if self.settings['uncertainty']=='interval95' else 'u_se'
                se = np.array([r[key] if r[key] is not None else np.nan for r in self.rows])
                ax.fill_between(xs, np.maximum(0,u-se), np.minimum(1,u+se), color=BLUE, alpha=0.13)
            rhs = ax.twinx()
            rhs.plot(xs, [r['mean'] for r in self.rows], color=GOLD, marker='.', lw=1.2)
            rhs.set_ylabel('cd/m²', color=GOLD, fontsize=8)
            rhs.tick_params(labelsize=8, colors=GOLD)
            rhs.yaxis.set_major_locator(MaxNLocator(4))
            for edge in rhs.spines.values():
                edge.set_visible(False)
        ax.set_xlabel(x_label, fontsize=8, color=GREY, labelpad=1)
        ax.tick_params(labelsize=8, colors=GREY, length=3)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=not self.scan))
        ax.set_axisbelow(True)
        ax.grid(True, color='#e1e8f0', lw=0.65)
        for edge in ax.spines.values():
            edge.set_color(LINE)
        self.chart.draw_idle()

    def plot_click(self, event):
        if not self.rows or not event.inaxes or not hasattr(self, 'plot'):
            return
        x, y = self.plot.transData.inverted().transform((event.x, event.y))
        axes = list(self.settings.get('axes', {}))
        if self.scan:

            def score(r):
                return sum(
                    ((r['params'][key] - value) / np.ptp(self.settings['axes'][key])) ** 2
                    for key, value in zip(axes, (x, y))
                )

            i = min(range(len(self.rows)), key=lambda j: score(self.rows[j]))
        else:
            i = min(max(round(x) - 1, 0), len(self.rows) - 1)
        self.table.selectRow(i)

    def selected(self):
        idx = self.table.currentRow()
        if not 0 <= idx < len(self.rows):
            return
        r = self.rows[idx]
        items = [r.get('backend',''),f"种子 {r['seed']}"]
        if self.scan:
            for key, val in r['params'].items():
                items.append(f"{self.var_names[key]} {val:.7g}")
            if r['center_edge'] is not None:
                items.append(f"中心 / 外圈 {r['center_edge']:.3f}")
        else:
            if r['mean_se'] is not None:
                items.append(f"平均亮度标准误 {r['mean_se']:.4g} cd/m²")
            items.append(f"共 {r['cumulative_total_rays']:,} 条光线")
            items.append(f"本批 U {r['batch_uniformity']:.2%}")
            if r['u_half95'] is not None:
                items.append(f"U 约 95% 区间 {r['u_low95']:.2%}～{r['u_high95']:.2%}")
                items.append(f"分半漂移 {r['split_drift']*100:.3f} · 半差 {r['split_half_gap']*100:.3f} 个百分点")
        if r['warning']:
            items.append(r['warning'])
        self.detail.setText('   /   '.join(items))
        self.refresh_actions()

    def refresh_actions(self):
        ready = self.study is not None and bool(self.rows) and self.dialog.worker is None
        self.export_csv.setEnabled(ready)
        self.export_json.setEnabled(ready)
        if self.scan:
            self.best_button.setEnabled(ready and self.study['best_index'] is not None)
            self.apply_button.setEnabled(ready and 0 <= self.table.currentRow() < len(self.rows))

    def select_best(self):
        idx = self.study['best_index']
        if idx is not None:
            self.table.selectRow(idx)
            self.table.scrollToItem(self.table.item(idx, 0))

    def apply(self):
        idx = self.table.currentRow()
        if self.dialog.worker or self.study is None or idx < 0:
            return
        project = candidate_project(self.study, idx)
        if self.restore_rays.isChecked():
            project['rays'] = self.project['rays']
        self.dialog.selected_project = project
        self.dialog.accept()

    def export(self, ext):
        path, _ = W.QFileDialog.getSaveFileName(
            self, '导出分析结果', f"{self.study['mode']}.{ext}", f'{ext.upper()} (*.{ext})'
        )
        if not path:
            return
        try:
            if not Path(path).suffix:
                path += '.' + ext
            bundle = getattr(self.dialog.parent(), 'bundle_dir', None)
            if bundle and Path(path).suffix.lower() == '.json':
                # Replaying a scan must still work after the desktop project closes.
                from project_bundle import copy_inputs
                project = deepcopy(self.study['project'])
                with copy_inputs(project, Path(path).resolve().parent, only_from=Path(bundle.name).resolve()):
                    export_study(dict(self.study, project=project), path)
            else:
                export_study(self.study, path)
            self.dialog.status.setText('已导出 ' + Path(path).name)
        except Exception as exc:
            W.QMessageBox.warning(self, '无法导出', str(exc))


class StudyDialog(W.QDialog):
    """Accept an explicit candidate or the selected adaptive sampling settings."""

    def __init__(self, project, parent=None, mode='scan'):
        super().__init__(parent)
        self.project = deepcopy(project)
        self.selected_project = self.worker = self.active = None
        self._close_after_stop = False
        self.setWindowTitle('参数分析与自动优化')
        self.setWindowIcon(icon('plot'))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setStyleSheet(STYLE + 'QPushButton#sub:disabled {color:#9ba9ba; border-color:#e1e6ec;}')
        self.setMinimumSize(915, 554)
        bounds = W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1120, bounds.width() - 24), min(732, bounds.height() - 60))
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.tabs = W.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.scan = _Page(self, True)
        self.convergence = _Page(self, False)
        self.tabs.addTab(self.scan, icon('grid'), '参数扫描与优化')
        self.tabs.addTab(self.convergence, icon('plot'), '收敛与统计误差')
        self.tabs.setCurrentIndex(int(mode == 'convergence'))
        outer.addWidget(self.tabs, 1)
        foot, line = panel('header', (10, 7, 10, 7), 10, True)
        self.status = label('就绪', 12, INK)
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        line.addWidget(self.status, 1)
        self.progress = W.QProgressBar()
        self.progress.setFixedSize(166, 7)
        self.progress.setTextVisible(False)
        line.addWidget(self.progress)
        self.stop_button = _button('停止计算', self.stop, None, 'sub')
        self.stop_button.setEnabled(False)
        line.addWidget(self.stop_button)
        self.dismiss = _button('关闭', self.reject, None, 'sub')
        line.addWidget(self.dismiss)
        outer.addWidget(foot)
        self.tabs.currentChanged.connect(self.sync_status)

    def sync_status(self):
        page = self.tabs.currentWidget()
        study = page.study
        message = '就绪'
        if study:
            message = {
                'completed': '扫描完成，应用选中方案后按 F5 复算',
                'limit': '已达到批次上限，未满足收敛条件',
                'converged': '统计误差已达标',
                'cancelled': '已停止，保留已完成的记录',
            }[study['status']]
            message += f"   /   已完成 {len(study['rows'])} 项"
            try:
                changed = page.arguments() != page.settings
            except ValueError:
                changed = True
            if changed:
                message = '设置已更改，表格与导出仍为上次运行结果'
        self.status.setText(message)
        self.progress.setRange(0, max(1, getattr(page, 'total', 1)))
        self.progress.setValue(len(page.rows))

    def launch(self, page, fn, settings):
        self.active = page
        self.worker = _Worker(fn, self.project, settings)
        page.editor.setEnabled(False)
        page.refresh_actions()
        self.tabs.setTabEnabled(1 - self.tabs.currentIndex(), False)
        self.stop_button.setEnabled(True)
        page.total = page.count
        self.progress.setRange(0, page.total)
        self.progress.setValue(0)
        self.status.setText('正在计算…')
        self.worker.row_ready.connect(page.append)
        self.worker.finished.connect(self.finish)
        self.worker.start()

    def stop(self):
        if self.worker is not None:
            self.worker.stop_requested.set()
            self.status.setText('正在停止追迹…')
            self.stop_button.setEnabled(False)

    def finish(self):
        w, page = self.worker, self.active
        self.worker = self.active = None
        w.deleteLater()
        page.editor.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.tabs.setTabEnabled(1 - self.tabs.currentIndex(), True)
        page.study = w.result
        page.chart_timer.stop()
        page.redraw()
        if w.error:
            self.status.setText('计算中断，未完成的研究未保存')
            page.summary.setText('求解失败')
            err = W.QMessageBox(W.QMessageBox.Warning, '求解失败', w.error[0], W.QMessageBox.Ok, self)
            err.setDetailedText(w.error[1])
            err.exec_()
        else:
            self.sync_status()
            if not page.rows:
                page.summary.setText('未完成任何求解')
            elif page.scan:
                page.select_best()
            elif page.study['status'] == 'limit':
                page.table.item(len(page.rows) - 1, 6).setText('未收敛')
        page.refresh_actions()
        if self._close_after_stop:
            self._close_after_stop = False
            self.reject()

    def reject(self):
        if self.worker is not None:
            self._close_after_stop = True
            self.stop()
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)
