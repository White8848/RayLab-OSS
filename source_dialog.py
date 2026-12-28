"""逐灯编辑。所有操作作用于私有副本，主窗口在对话框确认后接收 values()。"""
from copy import deepcopy
import math
from pathlib import Path

from adaptive_trace import ray_budget
from app_paths import DIALOG_DIR
from light_sources import emitter_list, array_copies, source_basis, summary, angular_info
from ui_kit import (C, W, Qt, STYLE, Decimal, Integer, BLUE, GOLD, INK, GREY, Combo,
                    label, pict, row, panel, divider, make_button, note, icon)


_NAMES = {"cosine": "余弦幂分布", "angular": "轴对称配光曲线", "rays": "加权光线文件"}
_SHORT = {"cosine": "余弦幂", "angular": "配光", "rays": "光线"}


def _number(name, lo=-1e8, hi=1e8, step=.1, value=0, integer=False):
    obj = Integer() if integer else Decimal()
    obj.setObjectName(name)
    obj.setAccessibleName(name)
    obj.setLocale(C.QLocale.c())
    if not integer:
        obj.setDecimals(9)
        obj.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
    obj.setRange(lo, hi)
    obj.setSingleStep(step)
    obj.setValue(value)
    obj.setAlignment(Qt.AlignRight)
    obj.setMinimumWidth(61)
    obj.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
    obj.setKeyboardTracking(False)
    return obj


def _button(text, fn, glyph=None, primary=False):
    obj = make_button(text, fn, glyph, "run" if primary else "sub")
    obj.setAutoDefault(False)
    return obj


class _ArrayDialog(W.QDialog):
    def __init__(self, axis, lamp, parent):
        super().__init__(parent)
        self.setWindowTitle("矩形阵列")
        self.axis, self.lamp = axis, lamp
        self.resize(418, 282)
        u, v = "XYZ".replace(axis[1], "")
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(label(f"在 {u}{v} 平面复制所选 LED", 15, INK, 600))
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(12)
        for i, title in enumerate(("方向", "数量", "间距 (mm)")):
            grid.addWidget(label(title, 12), 0, i)
        self.counts, self.pitches = [], []
        for k, name in enumerate((f"列  /  {u}", f"行  /  {v}")):
            count = _number(f"count{k}", 1, 1024, 1, 2, True)
            pitch = _number(f"pitch{k}", value=max(1., 2*lamp.get("led_size", 1.)))
            self.counts.append(count)
            self.pitches.append(pitch)
            grid.addWidget(label(name, 13, INK), 1+k, 0)
            grid.addWidget(count, 1+k, 1)
            grid.addWidget(pitch, 1+k, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        layout.addLayout(grid)
        self.center = Combo({False: "保留原灯位置，从第一行第一列排布", True: "以原灯位置为整个阵列的中心"})
        layout.addWidget(self.center)
        self.info = note("")
        layout.addWidget(self.info)
        footer = row()
        footer.addStretch()
        footer.addWidget(_button("取消", self.reject))
        self.apply = _button("生成阵列", self.accept, primary=True)
        footer.addWidget(self.apply)
        layout.addLayout(footer)
        for control in self.counts + self.pitches:
            control.valueChanged.connect(self._refresh)
        self._refresh()

    def _refresh(self):
        total = self.counts[0].value() * self.counts[1].value()
        bad = any(c.value() > 1 and p.value() == 0 for c, p in zip(self.counts, self.pitches))
        self.apply.setEnabled(not bad and 1 < total <= 1024)
        if bad:
            text = "多行或多列时，对应间距不能为零。"
        elif not 1 < total <= 1024:
            text = "单次阵列请选 2 至 1024 颗，较大的阵列可分批生成。"
        else:
            text = f"含所选灯共 {total} 颗，其他灯保持不变。间距为负时反向排列。请检查光源与结构有无重叠。"
        self.info.setText(text)

    def copies(self):
        return array_copies(self.lamp, self.axis, *(w.value() for w in self.counts),
                            *(w.value() for w in self.pitches), centered=self.center.currentData())


class SourceDialog(W.QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("光源管理与阵列")
        self.setWindowIcon(icon("light"))
        self.setStyleSheet(STYLE)
        screen = self.screen().availableGeometry()
        self.resize(min(screen.width()-48, 1016), min(screen.height()-76, 694))
        self.axis = project["axis"]
        self.materials = project.get("materials", [])
        self.sampling = project
        self.lamps = emitter_list(project)
        self.loading = False
        self.index = 0
        self.controls = {}
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header, h = panel("header", (15, 10, 15, 10), 8, True)
        h.addWidget(pict("light", 20))
        h.addWidget(label("LED 光源", 15, INK, 600))
        h.addWidget(label(f"接收轴 {self.axis}    ·    各灯可独立倾转", 12))
        h.addStretch()
        h.addWidget(_button("复制所选", self.duplicate, "light"))
        h.addWidget(_button("矩形阵列", self.array, "grid"))
        self.remove = _button("删除所选", self.delete)
        h.addWidget(self.remove)
        layout.addWidget(header)
        middle, line = panel("body", (0, 0, 0, 0), 0, True)
        self.table = W.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["启用", "光源", "类型", "中心坐标  X / Y / Z  (mm)"])
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, size in enumerate((54, 78, 63)):
            self.table.setColumnWidth(i, size)
        self.table.setMinimumWidth(307)
        self.table.currentCellChanged.connect(self.select)
        self.table.itemChanged.connect(self.check)
        line.addWidget(self.table, 4)
        rule = W.QFrame()
        rule.setObjectName("rule")
        rule.setFixedWidth(1)
        line.addWidget(rule)
        edit, form = panel("body", (16, 11, 16, 10), 7)
        self.title = label("", 14, INK, 600)
        form.addWidget(self.title)
        self.mode = Combo(_NAMES)
        self.mode.setAccessibleName("光源模式")
        self.mode.currentIndexChanged.connect(self.mode_changed)
        form.addWidget(self.mode)
        self.fileline = W.QWidget()
        file_row = W.QHBoxLayout(self.fileline)
        file_row.setContentsMargins(0, 0, 0, 0)
        self.filename = W.QLineEdit()
        self.filename.setReadOnly(True)
        self.filename.setPlaceholderText("尚未选择文件")
        file_row.addWidget(self.filename, 1)
        file_row.addWidget(_button("浏览…", self.browse, "open"))
        form.addWidget(self.fileline)
        self.anglebox, angular_form = panel("body", (0,0,0,0), 5)
        choices = row(8)
        self.policy = Combo({"strict": "严格 0° 至 90°", "zero": "缺角不发光", "hold": "延伸端点值"})
        self.policy.setAccessibleName("缺角处理")
        self.policy.setToolTip("严格模式要求完整的前半球配光。其余两种按选择处理首尾缺角，"
                               "跨过 90° 时线性插值并舍弃后半球。")
        self.calibration = Combo({"mcd": "轴向光强 (mcd)", "flux": "前半球通量 (lm)"})
        self.calibration.setAccessibleName("配光定标")
        for title, control in (("缺角处理", self.policy), ("定标", self.calibration)):
            choices.addWidget(label(title, 12, INK))
            choices.addWidget(control, 1)
            control.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            control.setMinimumWidth(128)
        self.policy.currentIndexChanged.connect(self._policy_changed)
        self.calibration.currentIndexChanged.connect(self._calibration_changed)
        angular_form.addLayout(choices)
        self.angle_info = note("")
        angular_form.addWidget(self.angle_info)
        self.angle_error = ""
        form.addWidget(self.anglebox)
        self.rgb_title = label("", 12, INK)
        form.addWidget(self.rgb_title)
        self._triple(form, "mcd", "RGB", 0, 1.)
        self.rayline = self._single(form, "ray_flux_lm", "整灯光通量 (lm)", 0., 1e8, .1)
        self.angleline = self._single(form, "angle_flux_lm", "前半球总通量 (lm)", 0., 1e8, .1)
        form.addWidget(divider())
        media = {-1: "空气"}
        for i, material in enumerate(self.materials):
            if material.get("kind") == "glass":
                media[i] = f"{i}   {material.get('name', '透明零件')}"
        self.medium = Combo(media)
        self.medium.setAccessibleName("起始介质")
        self.medium.setToolTip("序号从 0 开始。只选择实际包围发光点的透明零件。"
                               "若同一灯内不同点处于不同介质，请分别设置光源。")
        self.medium.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.medium.currentIndexChanged.connect(self._medium_changed)
        media_row = row()
        media_row.addWidget(label("起始介质", 12, INK))
        media_row.addWidget(self.medium, 1)
        form.addLayout(media_row)
        form.addWidget(label("灯中心坐标 (mm)", 12, INK))
        self._triple(form, "source", "XYZ", -1e8, .1)
        pair = row(12)
        self.sizeline = self._single(pair, "led_size", "封装边长 (mm)", 0., 1e8, .1)
        self._single(pair, "rotation", "绕轴旋转 (°)", -3600., 3600., 5.)
        form.addLayout(pair)
        pair = row(12)
        self._single(pair, "tilt", "倾角 (°)", 0., 180., 1.)
        self._single(pair, "azimuth", "方位角 (°)", -3600., 3600., 5.)
        form.addLayout(pair)
        self.expline = self._single(form, "exponent", "余弦指数", .01, 100., .1)
        self.direction = label("", 12, BLUE)
        form.addWidget(self.direction)
        self.hint = note("")
        form.addWidget(self.hint)
        form.addStretch()
        self.state = note("")
        form.addWidget(self.state)
        scroll = W.QScrollArea()
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(456)
        scroll.setWidget(edit)
        line.addWidget(scroll, 5)
        layout.addWidget(middle, 1)
        foot, h = panel("foot", (14, 9, 14, 9), 8, True)
        self.totals = label("", 12, INK)
        self.totals.setWordWrap(True)
        self.totals.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        h.addWidget(self.totals, 1)
        h.addWidget(_button("取消", self.reject))
        self.apply = _button("应用光源设置", self.accept, primary=True)
        h.addWidget(self.apply)
        layout.addWidget(foot)
        self.rebuild(0)

    def _single(self, layout, key, title, lo, hi, step):
        box = W.QWidget()
        line = W.QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(label(title, 12, INK))
        self._input(line, key, lo, hi, step)
        layout.addWidget(box)
        return box

    def _triple(self, layout, key, names, lo, step):
        line = row()
        for j, name in enumerate(names):
            color = ("#a74239", "#087e67", "#1660ba")[j] if key == "mcd" else GREY
            line.addWidget(label(name, 12, color, 600))
            self._input(line, key+str(j), lo, 1e8, step)
        layout.addLayout(line)

    def _input(self, layout, key, lo, hi, step):
        edit = _number(key, lo, hi, step)
        self.controls[key] = edit
        edit.valueChanged.connect(lambda value: self._change(key, float(value)))
        layout.addWidget(edit, 1)

    def values(self):
        return dict(deepcopy(self.lamps[0]), extra_sources=deepcopy(self.lamps[1:]))

    def rebuild(self, index):
        self.loading = True
        self.table.setRowCount(len(self.lamps))
        for i in range(len(self.lamps)):
            for col in range(4):
                item = W.QTableWidgetItem()
                if col == 0:
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if self.lamps[i].get("enabled", True) else Qt.Unchecked)
                self.table.setItem(i, col, item)
            self._row(i)
        self.table.setCurrentCell(index, 1)
        self.loading = False
        self.select(index)

    def _row(self, index):
        lamp = self.lamps[index]
        texts = [f"LED {index+1}", _SHORT[lamp.get("source_mode", "cosine")],
                 " / ".join(f"{val:.6g}" for val in lamp["source"])]
        with C.QSignalBlocker(self.table):
            for col, value in enumerate(texts, 1):
                self.table.item(index, col).setText(value)
                self.table.item(index, col).setToolTip(value)

    def select(self, index, *_):
        if self.loading or index < 0:
            return
        self.loading = True
        self.index = index
        lamp = self.lamps[index]
        self.remove.setEnabled(index > 0)
        self.remove.setToolTip("首灯保留为工程主灯，取消勾选即可关闭。" if index == 0 else "删除当前附加灯")
        self.mode.setCurrentIndex(self.mode.findData(lamp.get("source_mode", "cosine")))
        medium = lamp.get("source_medium", -1)
        if self.medium.findData(medium) < 0:
            self.medium.addItem(f"{medium}   无效透明零件，请重新选择", medium)
        self.medium.setCurrentIndex(self.medium.findData(medium))
        self.policy.setCurrentIndex(self.policy.findData(lamp.get("angle_policy", "strict")))
        cal = "flux" if lamp.get("angle_flux_lm") is not None else "mcd"
        self.calibration.setCurrentIndex(self.calibration.findData(cal))
        for key, edit in self.controls.items():
            if key[-1].isdigit():
                value = lamp[key[:-1]][int(key[-1])]
            elif key == "angle_flux_lm" and lamp.get(key) is None:
                value = 1.
            else:
                value = lamp.get(key, 1. if key in ("led_size", "exponent", "ray_flux_lm") else 0.)
            edit.setValue(float(value))
        self.loading = False
        self._mode_widgets()
        self.refresh()

    def check(self, item):
        if not self.loading and item.column() == 0:
            self.lamps[item.row()]["enabled"] = item.checkState() == Qt.Checked
            self.refresh()

    def _change(self, key, value):
        if self.loading:
            return
        lamp = self.lamps[self.index]
        if key[-1].isdigit():
            lamp[key[:-1]][int(key[-1])] = value
        else:
            lamp[key] = value
        self._row(self.index)
        self.refresh()

    def mode_changed(self, *_):
        if self.loading:
            return
        lamp = self.lamps[self.index]
        lamp["source_mode"] = self.mode.currentData()
        if lamp["source_mode"] == "rays" and "ray_flux_lm" not in lamp:
            default = sum(lamp["mcd"]) * .002 * math.pi / (1. + lamp.get("exponent", 1.))
            lamp["ray_flux_lm"] = max(default, 1e-6) if default else 1.
            self.controls["ray_flux_lm"].setValue(lamp["ray_flux_lm"])
        self._mode_widgets()
        self._row(self.index)
        self.refresh()

    def _medium_changed(self):
        if not self.loading:
            self._change("source_medium", self.medium.currentData())

    def _policy_changed(self):
        if not self.loading:
            self._change("angle_policy", self.policy.currentData())

    def _calibration_changed(self):
        if self.loading:
            return
        lamp = self.lamps[self.index]
        if self.calibration.currentData() == "flux":
            # Keep the previous luminous flux when possible. A curve with no
            # axial intensity needs an explicit target, initially 1 lm.
            try:
                total = summary(dict(lamp, axis=self.axis, enabled=True))[0] or 1.
            except ValueError:
                total = 1.
            lamp["angle_flux_lm"] = total
            with C.QSignalBlocker(self.controls["angle_flux_lm"]):
                self.controls["angle_flux_lm"].setValue(total)
        else:
            lamp["angle_flux_lm"] = None
        self._mode_widgets()
        self.refresh()

    def _mode_widgets(self):
        mode = self.mode.currentData()
        angular, rays = mode == "angular", mode == "rays"
        self.fileline.setVisible(angular or rays)
        calibrated = angular and self.calibration.currentData() == "flux"
        self.anglebox.setVisible(angular)
        self.angleline.setVisible(calibrated)
        self.rayline.setVisible(rays)
        self.sizeline.setVisible(not rays)
        self.expline.setVisible(mode == "cosine")
        self.rgb_title.setText("RGB 光通量比例权重（全零关闭）" if rays or calibrated else "RGB 轴向光强 (mcd)")
        path = str(self.lamps[self.index].get("ray_csv" if rays else "angle_csv", ""))
        self.filename.setText(Path(path).name if path else "")
        self.filename.setToolTip(path)
        if rays:
            text = "7 列局部光线，位置 mm、方向、相对权重。整灯 lm 需按实测填写，初始值由余弦模型估算。"
        elif angular:
            text = ("角度与相对光强两列，或轴对称 IES。按前半球立体角积分，三色共用曲线。"
                    + ("请核对实际前向通量。" if calibrated else "0° 处无光时请改用总通量。"))
        else:
            text = "指数 1 为朗伯光源，封装边长为 0 表示点光源。阵列只复制光源，不复制结构。"
        self.hint.setText(text)

    def browse(self):
        rays = self.mode.currentData() == "rays"
        filters = "光线 (*.csv *.txt)" if rays else "配光 (*.csv *.txt *.ies)"
        filename, _ = W.QFileDialog.getOpenFileName(self, "选择光线" if rays else "选择配光", str(DIALOG_DIR), filters)
        if filename:
            self._attach(filename)

    def _attach(self, path):
        self.lamps[self.index]["ray_csv" if self.mode.currentData() == "rays" else "angle_csv"] = path
        self._mode_widgets()
        self.refresh()

    def duplicate(self):
        lamp = deepcopy(self.lamps[self.index])
        _, h, _ = source_basis(self.axis)
        lamp["source"] = (lamp["source"] + max(1., lamp.get("led_size", 1.))*h).tolist()
        self.lamps.append(lamp)
        self.rebuild(len(self.lamps)-1)

    def delete(self):
        if self.index:
            self.lamps.pop(self.index)
            self.rebuild(min(self.index, len(self.lamps)-1))

    def array(self):
        dialog = _ArrayDialog(self.axis, self.lamps[self.index], self)
        if dialog.exec_() == W.QDialog.Accepted:
            self.lamps[self.index:self.index+1] = dialog.copies()
            self.rebuild(self.index)
        dialog.deleteLater()

    def refresh(self):
        lamp = self.lamps[self.index]
        n, _, _ = source_basis(self.axis, lamp.get("tilt", 0.), lamp.get("azimuth", 0.))
        u, v = "XYZ".replace(self.axis[1], "")
        self.direction.setText("出光方向  ({:.4f}, {:.4f}, {:.4f})    ·    方位角从 +{} 指向 +{}".format(*n, u, v))
        self.angle_error = ""
        if lamp.get("source_mode") == "angular":
            self.angle_info.setText(self._angle_summary(lamp))
            self.angle_info.setStyleSheet(f"color:{GOLD if self.angle_error else GREY};font-size:12px;")
        try:
            flux, count = summary(dict(self.lamps[0], axis=self.axis, materials=self.materials,
                                       extra_sources=self.lamps[1:]))
            current, _ = summary(dict(lamp, axis=self.axis, materials=self.materials))
            self.title.setText(f"LED {self.index+1}    ·    {current:.5g} lm")
            self.totals.setText(f"{len(self.lamps)} 颗 LED    ·    点亮 {count} 个通道    ·    "
                                f"{flux:.6g} lm    ·    {ray_budget(self.sampling, count)}")
            self.state.setText("所有光源已关闭，可继续编辑。运行前至少点亮一个通道。" if count == 0 else "")
            self.apply.setEnabled(True)
        except (ValueError, OSError) as exc:
            self.title.setText(f"LED {self.index+1}")
            self.state.setText("" if self.angle_error and self.angle_error in str(exc) else str(exc))
            self.totals.setText("请核对光源参数和文件")
            self.apply.setEnabled(False)
        self.state.setStyleSheet(f"color:{GOLD}; font-size:12px;")
        self.state.setVisible(bool(self.state.text()))
        self.totals.setToolTip(self.totals.text())

    def _angle_summary(self, lamp):
        if not lamp.get("angle_csv"):
            return "请选择两列配光数据或轴对称 IES 文件。"
        try:
            info = angular_info(lamp)
        except ValueError as error:
            self.angle_error = str(error)
            return self.angle_error
        lo, hi = info["start_deg"], info["end_deg"]
        lines = [f"原表 {lo:.7g}° 至 {hi:.7g}°，{info['samples']} 点"]
        if lo > 0 or hi < 90:
            regions = []
            if lo > 0:
                regions.append(f"0° 至 {lo:.7g}°")
            if hi < 90:
                regions.append(f"{hi:.7g}° 至 90°")
            lines.append("、".join(regions) + (" 不发光" if info["policy"] == "zero" else " 延伸端点值"))
        if hi > 90:
            description = "90° 插值" if info["interpolated_90"] else "90° 处截断"
            lines.append(f"{description}，舍弃后半球 {info['above_90']} 点")
        if info["lm_per_mcd"] is not None:
            lines.append(f"每 1000 mcd 积分 {1000*info['lm_per_mcd']:.6g} lm")
        else:
            lines.append(f"等效立体角 {info['peak_solid_angle_sr']:.6g} sr（按峰值）")
        if info["lm_per_mcd"] is None and lamp.get("angle_flux_lm") is None:
            self.angle_error = "0° 处无光，不能用轴向光强定标，请改用前半球总通量（lm）"
            return "    ·    ".join(lines[:-1]) + "\n" + self.angle_error
        return "    ·    ".join(lines[:2]) + ("\n" + "    ·    ".join(lines[2:]) if len(lines) > 2 else "")

    def accept(self):
        for edit in self.controls.values():
            if edit.hasFocus():
                edit.interpretText()
        self.refresh()
        if self.apply.isEnabled():
            super().accept()
