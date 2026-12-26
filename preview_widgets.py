"""只读的亮度和径向分布预览。"""
import math

import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from assembly_plot import profile_data
from compare_panel import _LEVELS, _image, _font, INK, QUIET, BLUE, LINE

Qt = C.Qt


def _tick(value):
    if value == 0:
        return "0"
    if abs(value) >= 1e5 or abs(value) < .01:
        return f"{value:.2g}"
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.{2 if value < 10 else 1}f}".rstrip("0").rstrip(".")


class _Preview(W.QWidget):
    clicked = C.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.ready = False

    def set_result(self, cfg, result):
        self.ready = cfg is not None and result is not None
        if self.ready:
            self._prepare(cfg, np.asarray(result["luminance"], dtype=float))
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        p = G.QPainter(self)
        try:
            p.fillRect(self.rect(), Qt.white)
            if self.ready:
                self._draw(p, self.width(), self.height())
            else:
                p.setFont(_font(12))
                p.setPen(G.QColor(QUIET))
                p.drawText(self.rect(), Qt.AlignCenter, "等待仿真结果")
            if self.hasFocus():
                p.setPen(G.QPen(G.QColor(BLUE), 1, Qt.DotLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        finally:
            p.end()


class MiniMap(_Preview):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setToolTip("线性亮度色标，单击查看完整亮度图")
        self.setAccessibleName("打开正面亮度图")

    def _prepare(self, cfg, values):
        self.peak = float(values.max())
        self.field = _image(values, self.peak, False, False)

    def _draw(self, p, w, h):
        size = min(w - 81, h - 14)
        if size < 8:
            return
        x, y = (w - size - 68)//2, (h - size)//2
        area = C.QRect(x, y, size, size)
        p.drawImage(area, self.field)
        p.setPen(G.QColor(LINE))
        p.drawRect(area.adjusted(-1, -1, 0, 0))
        left, top, bottom = x + size + 12, y + 5, y + size - 5
        palette = G.QLinearGradient(left, bottom, left, top)
        for i in range(0, 513, 16):
            palette.setColorAt(i/512, G.QColor(*map(int, _LEVELS[i])))
        bar = C.QRect(left, top, 9, bottom-top)
        if self.peak:
            p.fillRect(bar, G.QBrush(palette))
        else:
            p.fillRect(bar, G.QColor(*map(int, _LEVELS[0])))
        p.setFont(_font(11, number=True))
        p.setPen(G.QColor(QUIET))
        ticks = 4 if size >= 136 else 2
        for i in range(ticks+1):
            if not self.peak and i:
                continue
            at = round(bottom - (bottom-top)*i/ticks)
            p.drawLine(left+9, at, left+12, at)
            p.drawText(C.QRect(left+16, at-9, w-left-16, 18), Qt.AlignLeft | Qt.AlignVCenter,
                       _tick(self.peak*i/ticks))


class Spark(_Preview):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setToolTip("以接收面中心为原点，显示完整圆环内的平均亮度。单击查看曲线。")
        self.setAccessibleName("打开径向亮度曲线")

    def _prepare(self, cfg, values):
        self.radius, self.profile, _ = profile_data(cfg, values, "radial")
        self.limit = cfg["width"] / 2
        peak = float(self.profile.max()) or 1.
        step = 10**(math.floor(math.log10(peak)) - 1)
        self.high = math.ceil(peak / step) * step

    def _draw(self, p, w, h):
        p.setFont(_font(12, True))
        p.setPen(G.QColor(INK))
        p.drawText(C.QRect(8, 0, w-16, 21), Qt.AlignLeft | Qt.AlignVCenter, "径向亮度")
        p.setFont(_font(11, number=True))
        p.setPen(G.QColor(QUIET))
        p.drawText(C.QRect(64, 0, 65, 21), Qt.AlignLeft | Qt.AlignVCenter, "cd/m²")
        nt = 4 if w >= 260 else 2
        nv = 2 if h < 110 else 4
        labels = [_tick(self.high*i/nv) for i in range(nv+1)]
        left = 11 + max(p.fontMetrics().horizontalAdvance(s) for s in labels)
        top, bottom, right = 26, h-21, w-26
        if bottom <= top or right <= left:
            return
        for i, text in enumerate(labels):
            y = round(bottom - (bottom-top)*i/nv)
            p.setPen(G.QColor("#dbe8f5"))
            p.drawLine(left, y, right, y)
            p.setPen(G.QColor(QUIET))
            p.drawText(C.QRect(0, y-8, left-5, 16), Qt.AlignRight | Qt.AlignVCenter, text)
        for i in range(nt+1):
            x = round(left + (right-left)*i/nt)
            p.setPen(G.QColor("#e3edf6"))
            p.drawLine(x, top, x, bottom)
            p.setPen(G.QColor(QUIET))
            text = _tick(self.limit*i/nt) + (" mm" if i == nt else "")
            p.drawText(C.QRect(x-26, bottom+1, 52, 18), Qt.AlignCenter, text)
        p.setPen(G.QColor("#b9cee4"))
        p.drawLine(left, top, left, bottom)
        p.drawLine(left, bottom, right, bottom)
        x = left + (right-left)*self.radius/self.limit
        y = bottom - (bottom-top)*self.profile/self.high
        path = G.QPainterPath(C.QPointF(x[0], y[0]))
        for u, v in zip(x[1:], y[1:]):
            path.lineTo(float(u), float(v))
        fill = G.QPainterPath(path)
        fill.lineTo(float(x[-1]), bottom)
        fill.lineTo(float(x[0]), bottom)
        fill.closeSubpath()
        gradient = G.QLinearGradient(0, top, 0, bottom)
        gradient.setColorAt(0, G.QColor(88, 165, 248, 94))
        gradient.setColorAt(1, G.QColor(88, 165, 248, 20))
        p.setRenderHint(G.QPainter.Antialiasing)
        p.fillPath(fill, G.QBrush(gradient))
        p.setPen(G.QPen(G.QColor(BLUE), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
        if len(x) == 1:
            p.setBrush(G.QColor(BLUE))
            p.drawEllipse(C.QPointF(x[0], y[0]), 2., 2.)
