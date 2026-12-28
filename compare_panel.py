"""只读的方案比较页。固定操作仅保留当前亮度图和统计，不复制 CAD 或光线。"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from assembly import face_label, project_stats
from camera_model import camera, measurement_name
from desktop_ui import NUMBER_FONT, TEXT_FONT


Qt = C.Qt
INK, QUIET, LINE, BLUE, AMBER = "#1d3048", "#586b82", "#d4dce6", "#1262c5", "#a44f15"


@dataclass
class _Snapshot:
    cfg: dict
    image: np.ndarray
    mask: np.ndarray
    stats: dict
    caption: str
    warning: str = ""


def _snapshot(cfg, result, title):
    image = np.array(result["luminance"], dtype=float, copy=True, order="C")
    if image.ndim != 2 or image.shape[0] != image.shape[1] or not np.isfinite(image).all():
        raise ValueError("亮度矩阵无效")
    if "metrics" in result:
        stats = dict(result["metrics"])
        mask = result["roi_mask"]
    else:
        stats, mask = project_stats(cfg, image)
        if "roi_mask" in result and not np.array_equal(mask, result["roi_mask"]):
            raise ValueError("工程参数与存档评价区不一致")
        emitted = float(result["channel_flux"].sum())
        stats["efficiency"] = float(result["channel_budget"][:, 0].sum()) / emitted if emitted > 0 else 0.0
    stats["center_edge"] = stats["center"] / stats["edge"] if stats.get("edge", 0) > 0 else None
    return _Snapshot(
        deepcopy(cfg),
        image,
        np.array(mask, dtype=bool, copy=True),
        stats,
        str(title),
        str(result.get("warning", "")),
    )


def _equal(a, b, key, default=None):
    return np.array_equal(a.get(key, default), b.get(key, default))


def _conditions(first, second):
    a, b = first.cfg, second.cfg
    align = []
    for k, label in (("axis", "光轴"), ("width", "接收面宽度"), ("detector", "接收面位置")):
        if not _equal(a, b, k):
            align.append(label)
    if first.image.shape != second.image.shape:
        align.append("像素数")
    warnings = []
    if align:
        warnings.append("、".join(align) + "不同，已停用逐点差值")
    if (
        a.get("roi_mode") != b.get("roi_mode")
        or (a.get("roi_mode") == "face" and a.get("roi_face") != b.get("roi_face"))
        or not _equal(a, b, "roi")
        or (not align and not np.array_equal(first.mask, second.mask))
    ):
        warnings.append("评价区不同")
    ca, cb = camera(a), camera(b)
    if ca['enabled'] or cb['enabled']:
        if ca != cb:
            warnings.append('观察方式或相机参数不同')
    elif not _equal(a, b, "angle"):
        warnings.append(f"视锥半角不同（{a['angle']:g}° / {b['angle']:g}°）")
    if any(
        not _equal(a, b, k, default)
        for k, default in (
            ("source", None),
            ("led_size", 1.0),
            ("mcd", None),
            ("exponent", 1.0),
            ("rotation", 0.0),
            ("tilt", 0.0),
            ("azimuth", 0.0),
            ("enabled", True),
            ("extra_sources", []),
            ("source_mode", "cosine"),
            ("angle_csv", ""),
            ("ray_csv", ""),
            ("ray_flux_lm", None),
        )
    ):
        warnings.append("光源条件不同")
    if a.get("rays") != b.get("rays"):
        warnings.append("采样数不同")
    if Path(a.get("cache", "")).name != Path(b.get("cache", "")).name:
        warnings.append("模型或网格不同")
    if first.warning or second.warning:
        warnings.append("仿真有提示，悬停查看")
    return not align, warnings


def _num(x):
    if not np.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    if abs(x) >= 1e5 or abs(x) < 0.01:
        return f"{x:.2g}"
    return f"{x:,.{2 if abs(x) < 10 else 1}f}"


def _font(size=12, bold=False, number=False):
    font = G.QFont(NUMBER_FONT if number else TEXT_FONT)
    font.setPixelSize(size)
    font.setWeight(G.QFont.DemiBold if bold else G.QFont.Normal)
    return font


def _palette(stops):
    t = np.array([G.QColor(c).getRgb()[:3] for c in stops])
    return np.array(
        [np.interp(np.linspace(0, len(stops) - 1, 513), np.arange(len(stops)), col) for col in t.T],
        dtype=np.uint8,
    ).T.copy()


_LEVELS = _palette(
    ["#102641", "#164d84", "#137bc0", "#29b0c4", "#8fdbad", "#f6e873", "#ffaf42", "#ee5b26", "#a61e1a"]
)
_DIFF = _palette(["#124286", "#2784cd", "#9ad2f1", "#f7f9fb", "#ffc087", "#eb6e36", "#a82618"])


def _image(matrix, bound, signed, enhance):
    unit = matrix / (bound or 1.0)
    if enhance:
        unit = np.sign(unit) * np.sqrt(np.abs(unit))
    index = (unit + 1.0) * 256 if signed else unit * 512
    rgb = (_DIFF if signed else _LEVELS)[np.rint(index[::-1]).clip(0, 512).astype(int)]
    h, w = matrix.shape
    return G.QImage(rgb.data, w, h, w * 3, G.QImage.Format_RGB888).copy()


class _Maps(W.QWidget):
    probe = C.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumHeight(217)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.rectangles = []
        self.fields = []
        self.marker = None
        self.message = "请选择可用的计算结果"

    def display(self, a, b, aligned, enhance):
        self.marker = None
        self.fields, self.rectangles = [], []
        if a is not None and b is not None:
            self.enhance = enhance
            self.cfgs = (a.cfg, b.cfg, a.cfg)
            self.fields = [a.image, b.image, b.image - a.image if aligned else None]
            self.peak = max(float(a.image.max()), float(b.image.max()))
            self.span = float(np.abs(self.fields[2]).max()) if aligned else 0.0
            self.images = [
                _image(arr, self.peak if i < 2 else self.span, i == 2, enhance) if arr is not None else None
                for i, arr in enumerate(self.fields)
            ]
        self.update()

    def _legend(self, p, left, y, right, signed):
        palette = _DIFF if signed else _LEVELS
        width = right - left
        gradient = G.QLinearGradient(left, y, right, y)
        for step in range(0, 513, 16):
            gradient.setColorAt(step / 512, G.QColor(*map(int, palette[step])))
        bound = self.span if signed else self.peak
        if bound:
            p.fillRect(C.QRect(left, y, width, 9), G.QBrush(gradient))
        else:
            p.fillRect(C.QRect(left, y, width, 9), G.QColor(*map(int, palette[256 if signed else 0])))
        p.setFont(_font(11, number=True))
        p.setPen(G.QColor(QUIET))
        labels = [-bound, 0, bound] if signed else [0, bound * (0.25 if self.enhance else 0.5), bound]
        for j, value in enumerate(labels):
            if (not bound and j != 1) or (signed and width < 125 and bound and j == 1):
                continue
            alignment = (Qt.AlignLeft, Qt.AlignHCenter, Qt.AlignRight)[j]
            p.drawText(C.QRect(left, y + 10, width, 17), Qt.AlignVCenter | alignment, _num(value))

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("white"))
        p.setPen(G.QColor(QUIET))
        if not self.fields:
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        w, h = self.width(), self.height()
        cell = w // 3
        size = min(cell - 56, h - 83)
        top = 27 + max(0, h - size - 83) // 2
        self.rectangles = []
        for i, title in enumerate(("A   参考亮度", "B   对比亮度", "B − A   亮度差")):
            left = cell * i + (cell - size) // 2 + 12
            box = C.QRect(left, top, size, size)
            self.rectangles.append(box)
            p.setPen(G.QColor(INK))
            p.setFont(_font(12, True))
            p.drawText(C.QRect(cell * i, top - 25, cell, 20), Qt.AlignCenter, title + "  (cd/m²)")
            if self.images[i] is None:
                p.fillRect(box, G.QColor("#f1f4f8"))
                p.setPen(G.QColor(QUIET))
                p.drawText(box, Qt.AlignCenter, "坐标或采样不一致\n无法逐点相减")
                continue
            p.drawImage(box, self.images[i])
            p.setPen(G.QPen(G.QColor("#c4cfdd"), 1))
            p.drawRect(box.adjusted(-1, -1, 0, 0))
            p.setFont(_font(11, number=True))
            p.setPen(G.QColor(QUIET))
            half = self.cfgs[i]["width"] * 0.5
            axis = "XYZ".replace(self.cfgs[i]["axis"][-1], "")
            for j, v in enumerate((-half, 0, half)):
                pos = size * j // 2
                text = f"{v:.3g}"
                p.drawText(
                    C.QRect(left + pos - 25, top + size + 1, 50, 16),
                    Qt.AlignCenter,
                    axis[0] + " (mm)" if j == 1 else text,
                )
                p.drawText(
                    C.QRect(left - 39, top + size - pos - 9, 35, 18),
                    Qt.AlignRight | Qt.AlignVCenter,
                    axis[1] + " (mm)" if j == 1 else text,
                )
            if self.marker is not None:
                active, x, y = self.marker
                if active == i or self.fields[2] is not None:
                    px, py = left + int(x * size), top + int(y * size)
                    for color, line in (("#8035485d", 3), ("#ffffff", 1)):
                        p.setPen(G.QPen(G.QColor(color), line))
                        p.drawLine(px, top, px, top + size - 1)
                        p.drawLine(left, py, left + size - 1, py)
        l, r, d = self.rectangles
        self._legend(p, l.left(), top + size + 22, r.right() + 1, False)
        if self.fields[2] is not None:
            self._legend(p, d.left() - 7, top + size + 22, d.right() + 8, True)

    def mouseMoveEvent(self, event):
        for i, box in enumerate(self.rectangles):
            if self.fields[i] is None or not box.contains(event.pos()):
                continue
            n = len(self.fields[i])
            col = int((event.x() - box.left() + 0.5) * n / box.width())
            row = n - 1 - int((event.y() - box.top() + 0.5) * n / box.height())
            self.marker = (i, (col + 0.5) / n, 1 - (row + 0.5) / n)
            cfg = self.cfgs[i]
            u, v = "XYZ".replace(cfg["axis"][-1], "")
            x, z = (np.array([col + 0.5, row + 0.5]) / n - 0.5) * cfg["width"]
            labels = ("A", "B", "B−A")
            values = [
                f"{labels[k]}  {_num(arr[row, col])}"
                for k, arr in enumerate(self.fields)
                if k == i or self.fields[2] is not None
            ]
            self.probe.emit(
                f"{u}  {x:.3f} mm    {v}  {z:.3f} mm      |      " + "    ".join(values) + "   cd/m²"
            )
            self.update()
            return
        self.leaveEvent(event)

    def leaveEvent(self, event):
        if self.marker is not None:
            self.marker = None
            self.probe.emit("")
            self.update()


class _Combo(W.QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(G.QPen(G.QColor(QUIET), 1.4))
        x, y = self.width() - 12, self.height() // 2
        p.drawPolyline(G.QPolygon([C.QPoint(x - 4, y - 2), C.QPoint(x, y + 2), C.QPoint(x + 4, y - 2)]))

    def wheelEvent(self, event):
        event.ignore()


class ComparePanel(W.QWidget):
    """在内存中比较已固定结果和当前仿真。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("comparison")
        self.setStyleSheet("QWidget#compareBody, QScrollArea#compareScroll { background:white; border:0; }")
        self.data = {}
        self.stale = False
        self._last = None
        self._hint = ""
        self.titles = {"pin": "已固定结果", "live": "当前仿真"}
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = W.QScrollArea()
        scroll.setObjectName("compareScroll")
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = W.QWidget()
        body.setObjectName("compareBody")
        body.setMinimumWidth(470)
        scroll.setWidget(body)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(12, 8, 12, 7)
        layout.setSpacing(5)
        toolbar = W.QHBoxLayout()
        toolbar.setSpacing(7)
        self.selectors = []
        for tag in ("A", "B"):
            lab = self._label(tag, BLUE, 13, True)
            toolbar.addWidget(lab)
            combo = _Combo()
            combo.setMinimumWidth(85)
            combo.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
            combo.setAccessibleName("参考方案 A" if tag == "A" else "对比方案 B")
            for k, name in self.titles.items():
                combo.addItem(name, k)
            self.selectors.append(combo)
            toolbar.addWidget(combo, 1)
            if tag == "A":
                self.swap = W.QPushButton("互换")
                self.swap.setObjectName("sub")
                self.swap.setToolTip("互换 A、B，差值方向始终为 B 减 A")
                self.swap.clicked.connect(self._swap)
                toolbar.addWidget(self.swap)
        self.pin_button = W.QPushButton("固定当前")
        self.pin_button.setObjectName("sub")
        self.pin_button.clicked.connect(self.pin_current)
        toolbar.addWidget(self.pin_button)
        layout.addLayout(toolbar)
        self.selectors[1].setCurrentIndex(1)
        for combo in self.selectors:
            combo.currentIndexChanged.connect(self._refresh)
        row = W.QHBoxLayout()
        self.status = self._label("", QUIET)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        row.addWidget(self.status, 1)
        self.enhance = W.QPushButton("增强暗部")
        self.enhance.setObjectName("toggle")
        self.enhance.setCheckable(True)
        self.enhance.setToolTip("对色标采用平方根变换。读数和统计保留原始亮度。")
        self.enhance.setChecked(True)
        self.enhance.toggled.connect(self._refresh)
        row.addWidget(self.enhance)
        layout.addLayout(row)
        self.maps = _Maps()
        layout.addWidget(self.maps, 1)
        self.readout = self._label("", QUIET)
        self.readout.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.readout.setWordWrap(True)
        self.readout.setAlignment(Qt.AlignCenter)
        self.maps.probe.connect(lambda text: self.readout.setText(text or self._hint))
        layout.addWidget(self.readout)
        self.rows = [
            ("mean", "平均亮度  (cd/m²)", "评价区内所有像素的算术均值"),
            ("uniformity", "均匀度  P10 / P90", "将评价区分成面元后，亮度第 10 百分位与第 90 百分位之比"),
            (
                "center_edge",
                "中心 / 外圈",
                "中心区与外圈平均亮度的比值。接近 1 时差异较小，仍需结合分布图判断。",
            ),
            ("efficiency", "接收效率", "整个接收面捕获的光通量除以所有点亮通道的发出光通量"),
            ("p10", "P10  (cd/m²)", "评价区面元亮度的第 10 百分位"),
            ("p90", "P90  (cd/m²)", "评价区面元亮度的第 90 百分位"),
        ]
        table = W.QGridLayout()
        table.setSpacing(0)
        self.cells = {}
        for j, header in enumerate(("评价指标", "参考 A", "对比 B", "变化 B − A", "相对变化")):
            table.setColumnStretch(j, (28, 15, 15, 24, 18)[j])
            for i in range(len(self.rows) + 1):
                cell = self._label(header if not i else self.rows[i - 1][1] if not j else "", INK)
                cell.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
                cell.setAlignment((Qt.AlignRight if j else Qt.AlignLeft) | Qt.AlignVCenter)
                cell.setFixedHeight(26)
                if i and j:
                    cell.setTextInteractionFlags(Qt.TextSelectableByMouse)
                if i:
                    cell.setToolTip(
                        self.rows[i - 1][2] if j != 4 else "相对变化 = (B − A) / A，参考为零时不计算"
                    )
                cell.setStyleSheet(self._cell_style(i, j, INK))
                table.addWidget(cell, i, j)
                self.cells[i, j] = cell
        layout.addLayout(table)
        self._sync()

    @staticmethod
    def _cell_style(i, j, color):
        bg = "#f1f4f8" if not i else "#f6faff" if j == 3 else "#ffffff"
        weight = "600" if not i or j == 3 else "400"
        font = NUMBER_FONT if i and j else TEXT_FONT
        return (
            f"color:{color}; background:{bg}; border:0; border-bottom:1px solid {LINE};"
            f"padding:0 6px; font:{weight} {13 if i and j else 12}px '{font}';"
        )

    @staticmethod
    def _label(text, color, size=12, bold=False):
        w = W.QLabel(text)
        w.setTextFormat(Qt.PlainText)
        w.setStyleSheet(
            f"background:transparent; border:0; padding:0; font:{600 if bold else 400} "
            f"{size}px '{TEXT_FONT}'; color:{color};"
        )
        return w

    def set_current(self, cfg, result, caption="", stale=False):
        if result is self._last and result is not None and self.stale == bool(stale) and cfg is not None:
            return
        self.stale = bool(stale)
        if cfg is None or result is None:
            self.data.pop("live", None)
            self._last = None
        elif result is not self._last:
            self.data["live"] = _snapshot(cfg, result, caption or "当前仿真")
            self._last = result
        self._sync()

    def pin_current(self):
        if "live" not in self.data:
            return False
        self.data["pin"] = deepcopy(self.data["live"])
        self._sync("pin", "live")
        return True

    def _swap(self):
        self._sync(self.selectors[1].currentData(), self.selectors[0].currentData())

    def _sync(self, a=None, b=None):
        self.pin_button.setEnabled("live" in self.data)
        self.pin_button.setText("固定上次" if self.stale and "live" in self.data else "固定当前")
        self.pin_button.setToolTip(
            "将最近一次计算固定为 A，下一次计算自动显示在 B。再次固定会替换先前副本。"
            if "live" in self.data
            else "请先运行一次工程仿真"
        )
        for j, combo in enumerate(self.selectors):
            wanted = (a, b)[j] or combo.currentData()
            combo.blockSignals(True)
            for i, (key, name) in enumerate(self.titles.items()):
                snap = self.data.get(key)
                if key == "live" and self.stale:
                    name = "上次结果"
                if snap and snap.caption != name:
                    name += " · " + snap.caption
                combo.setItemText(i, name if snap else name + "（未就绪）")
                combo.model().item(i).setEnabled(snap is not None)
                combo.setItemData(i, name, Qt.ToolTipRole)
            combo.setCurrentIndex(combo.findData(wanted) if wanted else j)
            combo.setEnabled(len(self.data) == 2)
            combo.setToolTip(combo.currentText())
            combo.blockSignals(False)
        self._refresh()

    def _refresh(self):
        keys = [s.currentData() for s in self.selectors]
        a, b = [self.data.get(key) for key in keys]
        for s in self.selectors:
            s.setToolTip(s.currentText())
        ready = a is not None and b is not None
        self.swap.setEnabled(ready)
        if ready:
            aligned, warnings = _conditions(a, b)
        else:
            self.maps.message = ("点击“固定当前”，再调整参数并重新计算，即可比较两次结果。"
                                 if "live" in self.data else "请先运行工程仿真。")
            aligned, warnings = False, []
        if self.stale and "live" in keys:
            warnings.insert(0, "上次结果未包含待计算的修改")
        if ready and keys[0] == keys[1]:
            warnings.insert(0, "A、B 为同一结果")
        if not ready:
            text = ""
        elif warnings:
            text = "  ·  ".join(warnings)
        else:
            c = a.cfg
            roi = f"半径 {c['roi']:g} mm"
            if c.get("roi_mode") == "face":
                roi = face_label(c)
            text = f"光轴 {c['axis']}    ·    {measurement_name(c)}    ·    评价区 {roi}    ·    接收面 {c['width']:g} mm"
        self.status.setText(text)
        self.status.setStyleSheet(
            f"font:12px '{TEXT_FONT}'; color:{AMBER if warnings else QUIET};"
            "padding:0; background:transparent; border:0;"
        )
        self.status.setToolTip(
            "\n".join([text] + [f"{tag}  {s.warning}" for tag, s in zip("AB", (a, b)) if s and s.warning])
        )
        self.maps.display(a, b, aligned, self.enhance.isChecked())
        self._hint = (
            "悬停读取像素值    ·    A、B 共用"
            + ("平方根" if self.enhance.isChecked() else "线性")
            + "色标"
            + ("    ·    差值图蓝色变暗，橙红色变亮" if aligned else "")
        )
        self.readout.setText(self._hint if ready else "")
        for i, (key, _, _) in enumerate(self.rows, 1):
            cells = ["—"] * 4
            change = 0.0
            if ready and key == "uniformity" and any(s.stats.get("p90") == 0 for s in (a, b)):
                for j, s in enumerate((a, b)):
                    cells[j] = "— (P90=0)" if s.stats.get("p90") == 0 else f"{s.stats[key]:.2%}"
            elif ready and all(s.stats.get(key) is not None for s in (a, b)):
                x, y = (float(s.stats[key]) for s in (a, b))
                rate = key in ("uniformity", "efficiency")
                cells[0:2] = [f"{val:.2%}" if rate else _num(val) for val in (x, y)]
                change = y - x
                if key == "center_edge":
                    cells[0:2] = [f"{val:.3f}" for val in (x, y)]
                cells[2] = (
                    f"{100 * change:+.2f} 百分点" if rate else ("+" if change > 0 else "") + _num(change)
                )
                if key == "center_edge":
                    cells[2] = f"{change:+.3f}"
                if x:
                    cells[3] = f"{change/x:+.2%}"
            for j, text in enumerate(cells, 1):
                color = INK if j < 3 or change == 0 else BLUE if change > 0 else AMBER
                self.cells[i, j].setText(text)
                self.cells[i, j].setStyleSheet(self._cell_style(i, j, color))
