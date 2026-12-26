"""实测透光平板数据拟合对话框。仅在确认应用后由宿主更新材料。"""
from copy import deepcopy
from pathlib import Path

from slab_fit import fit_slab, apply_fit, FitCancelled, read_measurements, validate_measurements
from ui_kit import (C, W, Qt, Decimal, STYLE, BLUE, GREY, INK, GOLD, icon, pict,
                    label, panel, make_button, note, row, Combo)


class _FitWorker(C.QThread):
    stage = C.pyqtSignal(int, str)

    def __init__(self, rows, settings, parent):
        super().__init__(parent)
        self.rows = rows.copy()
        self.settings = settings
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = fit_slab(self.rows, **self.settings, progress=self.stage.emit,
                                   cancelled=self.isInterruptionRequested)
        except FitCancelled:
            pass
        except Exception as exc:
            self.error = str(exc)


def _button(text, fn, primary=False):
    obj = make_button(text, fn, kind="run" if primary else "sub")
    obj.setAutoDefault(False)
    return obj


class FitDialog(W.QDialog):
    def __init__(self, project, selection, parent=None):
        super().__init__(parent)
        self.material = deepcopy(project["materials"][selection])
        if self.material.get("kind") != "glass":
            raise ValueError("请选择透光介质")
        self.worker = None
        self.fit = None
        self._closing = False
        self.setWindowTitle("平板实测 · 材料参数拟合")
        self.setWindowIcon(icon("material"))
        self.setStyleSheet(STYLE)
        self.resize(896, 538)
        base = W.QVBoxLayout(self)
        base.setContentsMargins(0, 0, 0, 0)
        base.setSpacing(0)
        header, h = panel("header", (15, 10, 15, 10), 8, True)
        h.addWidget(pict("material", 21))
        h.addWidget(label("平板实测拟合", 15, INK, 600))
        h.addWidget(label(self.material["name"], 12))
        h.addStretch()
        self.load = _button("导入 CSV…", self.import_csv)
        self.add = _button("添加样片", self.add_row)
        self.remove = _button("删除所选行", self.remove_rows)
        for w in (self.load, self.add, self.remove):
            h.addWidget(w)
        base.addWidget(header)
        body, mid = panel("body", (15, 12, 15, 12), 9)
        base.addWidget(body, 1)
        mid.addWidget(note("输入同一材质、同一配方的光滑平板数据。正入射时，离轴占比 = 出射方向偏离正向超过 2.5° 的透射光通量 ÷ 总透射光通量。两项比率均按百分数填写。"))
        opts = row(7)
        self.inputs = {}
        for key, title, lo, hi, default in (("ior", "折射率 n", 1., 10., 1.52),
                                           ("g", "各向异性 g", -.999, .999, .75),
                                           ("loading", "样片添加量 (‰)", .000001, 1000., 3.)):
            opts.addWidget(label(title, 12, INK))
            w = Decimal()
            w.setObjectName(key)
            w.setAccessibleName(title)
            w.setLocale(C.QLocale.c())
            w.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
            w.setDecimals(7)
            w.setAlignment(Qt.AlignRight)
            w.setRange(lo, hi)
            w.setValue(float(self.material.get(key, default)) or (default if key == "loading" else 0.))
            w.setFixedWidth(86)
            w.valueChanged.connect(self.invalidate)
            self.inputs[key] = w
            opts.addWidget(w)
            opts.addSpacing(5)
        opts.addStretch()
        opts.addWidget(label("每片复核光线数", 12, INK))
        self.rays = Combo({32768: "32,768", 65536: "65,536", 262144: "262,144", 1000000: "1,000,000"})
        self.rays.setCurrentIndex(1)
        self.rays.setMinimumWidth(103)
        self.rays.currentIndexChanged.connect(self.invalidate)
        opts.addWidget(self.rays)
        mid.addLayout(opts)
        self.table = W.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["厚度 (mm)", "透射率 (%)", "离轴占比 (%)", "复核透射率 (%)",
                                              "复核离轴 (%)", "透射差 (百分点)", "离轴差 (百分点)"])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.table.setMinimumSize(760, 120)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.itemChanged.connect(self.invalidate)
        mid.addWidget(self.table, 1)
        mid.addWidget(note("前 3 列可编辑。差值为复核减实测。折射率和 g 在拟合时固定，使用多种厚度有助于区分散射与吸收。"))
        out, block = panel("section", (11, 8, 11, 8), 5)
        self.output = label("", 13, BLUE, 600)
        self.output.setWordWrap(True)
        self.details = note("")
        block.addWidget(self.output)
        block.addWidget(self.details)
        mid.addWidget(out)
        warn = "2.5° 以外的比例是本模型的离轴指标，不能作为标准雾度报告。拟合可能有多组解。仅更新 n、g、μa 和 3‰ 参考 μs，保留工程添加量。"
        if self.material.get("spectral"):
            warn += " 分色参数将继续优先覆盖拟合值。"
        if self.material.get("roughness") or self.material.get("surfaces"):
            warn += " 本次平板计算未使用工程表面规则与粗糙度。"
        mid.addWidget(note(warn, True))
        foot, f = panel("foot", (15, 9, 15, 9), 8, True)
        self.status = label("等待输入", 12, GREY)
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        f.addWidget(self.status, 1)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 10)
        self.progress.setFixedSize(100, 5)
        self.progress.setTextVisible(False)
        self.progress.hide()
        f.addWidget(self.progress)
        self.cancel = _button("取消", self.reject)
        self.run_button = _button("开始拟合", self.start)
        self.apply = _button("应用到材料", self.accept, True)
        for w in (self.cancel, self.run_button, self.apply):
            f.addWidget(w)
        base.addWidget(foot)
        self.add_row()
        self.table.setCurrentCell(0, 0)

    def _new_row(self, values=None):
        i = self.table.rowCount()
        self.table.insertRow(i)
        for j in range(7):
            cell = W.QTableWidgetItem()
            cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if j >= 3:
                cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            elif values is not None:
                cell.setText(f"{values[j]:.10g}")
            self.table.setItem(i, j, cell)

    def add_row(self):
        with C.QSignalBlocker(self.table):
            self._new_row()
        self.table.setCurrentCell(self.table.rowCount()-1, 0)
        self.invalidate()

    def remove_rows(self):
        rows = {cell.row() for cell in self.table.selectedIndexes()}
        with C.QSignalBlocker(self.table):
            for i in sorted(rows, reverse=True):
                self.table.removeRow(i)
            if not self.table.rowCount():
                self._new_row()
        self.invalidate()

    def import_csv(self):
        filename, _ = W.QFileDialog.getOpenFileName(self, "读取厚度和两项百分数", str(Path.home()),
                                                    "实测数据 (*.csv)")
        if not filename:
            return
        try:
            data = read_measurements(filename)
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(self, "无法导入平板数据", str(exc))
            return
        with C.QSignalBlocker(self.table):
            self.table.setRowCount(0)
            for d, t, h in data:
                self._new_row([d, 100*t, 100*h])
        self.invalidate()
        self.status.setText(f"已读入 {len(data)} 行，请确认百分数与仪器定义")

    def measurements(self):
        rows, indexes = [], []
        for i in range(self.table.rowCount()):
            fields = [self.table.item(i, j).text().strip() for j in range(3)]
            if not any(fields):
                continue
            try:
                values = [float(fields[0]), float(fields[1].rstrip("%％"))/100,
                          float(fields[2].rstrip("%％"))/100]
            except ValueError:
                raise ValueError(f"请在第 {i+1} 行完整填写厚度、透射率和离轴比例") from None
            rows.append(values)
            indexes.append(i)
        return validate_measurements(rows), indexes

    def invalidate(self, *_):
        if self.worker:
            return
        if self.fit is not None:
            with C.QSignalBlocker(self.table):
                for i in range(self.table.rowCount()):
                    for j in range(3, 7):
                        self.table.item(i, j).setText("")
        self.fit = None
        self.apply.setEnabled(False)
        self.status.setText("请填写或导入数据后开始拟合")
        self.output.setText("拟合参数尚未计算")
        m = self.material
        self.details.setText(f"当前材料    μs (3‰) {m['mu_s']:.6g} mm⁻¹    ·    μa {m['mu_a']:.6g} mm⁻¹"
                             f"    ·    工程添加量 {m.get('loading', 3.):g}‰")

    def _busy(self, busy):
        for w in (self.table, self.run_button, self.rays, self.load, self.add, self.remove, *self.inputs.values()):
            w.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.cancel.setText("停止拟合" if busy else "取消")

    def start(self):
        if self.worker:
            return
        self.invalidate()
        try:
            values, self.indexes = self.measurements()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        settings = {key: obj.value() for key, obj in self.inputs.items()}
        settings["rays"] = self.rays.currentData()
        self.worker = _FitWorker(values, settings, self)
        self.worker.stage.connect(self.stage)
        self.worker.finished.connect(self.complete)
        self._busy(True)
        self.stage(0, "准备正入射光线与平板网格…")
        self.worker.start()

    def stage(self, step, text):
        self.progress.setValue(step)
        self.status.setText(text)

    def complete(self):
        worker, self.worker = self.worker, None
        self._busy(False)
        worker.deleteLater()
        if self._closing:
            super().reject()
            return
        if worker.error:
            self.status.setText("拟合失败，未修改材料")
            W.QMessageBox.warning(self, "无法完成平板追迹", worker.error)
            return
        if worker.result is None:
            self.status.setText("已停止拟合")
            return
        f = self.fit = worker.result
        with C.QSignalBlocker(self.table):
            for i, sample, pred in zip(self.indexes, worker.rows, f["predictions"]):
                t, h = pred["transmission"], pred["off_axis"]
                for j, value in enumerate((t, h, t-sample[1], h-sample[2]), 3):
                    self.table.item(i, j).setText(f"{100*value:+.3f}" if j > 4 else f"{100*value:.3f}")
        self.output.setText(f"参考 μs (3‰)  {f['mu_s']:.6g} mm⁻¹     ·     吸收 μa  {f['mu_a']:.6g} mm⁻¹"
                            f"     ·     样片实际 μs  {f['mu_s_effective']:.6g} mm⁻¹")
        self.details.setText("。".join(f["warnings"]) or "已使用独立随机种子复核。请结合仪器误差评估适用性。")
        self.status.setToolTip(f["predictions"][0]["backend"])
        self.status.setText(f"复核 RMSE {100*f['rmse']:.3f} 个百分点    ·    最高未解算占比 {f['max_unresolved']:.3%}")
        self.apply.setEnabled(True)

    def values(self):
        if self.fit is None:
            raise ValueError("尚未完成拟合")
        return apply_fit(self.material, self.fit)

    def accept(self):
        if self.fit is not None and self.worker is None:
            super().accept()

    def reject(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.status.setText("正在停止…")
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self._closing = True
            self.worker.requestInterruption()
            event.ignore()
        else:
            super().closeEvent(event)
