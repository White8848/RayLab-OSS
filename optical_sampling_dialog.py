"""Preview optical constants at the three wavelengths used for a material snapshot."""

from desktop_ui import NUMBER_FONT
from open_materials import DEFAULT_RGB, absorption_mm
from ui_kit import (C, G, W, Qt, BLUE, GREY, INK, STYLE, Integer, icon, label,
                    make_button, note, panel, pict, row)


_COLORS = {'R': '#bb3342', 'G': '#07825c', 'B': '#1962c3'}


class _DispersionPlot(W.QWidget):
    def __init__(self, record):
        super().__init__()
        self.setMinimumSize(260, 98)
        self.setAccessibleName('折射率随波长变化的曲线')
        self.low, self.high = record.low, record.high
        # The curve is independent of the choice of RGB markers.
        self.curve = [(nm, record.at(nm)[0]) for nm in range(self.low, self.high + 1)]
        self.markers = {}

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.fillRect(self.rect(), G.QColor('#f7fafe'))
        font = G.QFont(NUMBER_FONT)
        font.setPixelSize(12)
        p.setFont(font)
        p.translate(62, 15)
        w, h = self.width() - 88, self.height() - 45
        values = [n for nm, n in self.curve]
        bottom, top = min(values), max(values)
        pad = max((top - bottom) * .12, .0001)
        bottom, top = bottom - pad, top + pad

        def x(nm):
            return w * (nm - self.low) / (self.high - self.low) if self.high > self.low else w / 2

        def y(n):
            return h * (top - n) / (top - bottom)

        grid = G.QColor('#d6e3f2')
        for nm in sorted({round(self.low + i * (self.high - self.low) / 4) for i in range(5)}):
            px = x(nm)
            p.setPen(grid)
            p.drawLine(C.QLineF(px, 0, px, h))
            p.setPen(G.QColor(GREY))
            p.drawText(C.QRectF(px - 24, h + 5, 48, 18), Qt.AlignCenter, str(nm))
        for i in range(3):
            n = bottom + i * (top - bottom) / 2
            py = y(n)
            p.setPen(grid)
            p.drawLine(C.QLineF(0, py, w, py))
            p.setPen(G.QColor(GREY))
            p.drawText(C.QRectF(-61, py - 9, 53, 18), Qt.AlignRight | Qt.AlignVCenter, f'{n:.5f}')
        p.setPen(G.QPen(G.QColor(BLUE), 1.8))
        p.drawPolyline(G.QPolygonF([C.QPointF(x(nm), y(n)) for nm, n in self.curve]))
        # Concentric markers keep all channels visible for monochromatic settings.
        for (nm, n), colors in self.markers.items():
            point = C.QPointF(x(nm), y(n))
            p.setPen(G.QPen(G.QColor(colors[0]), 1, Qt.DotLine))
            p.drawLine(point, C.QPointF(point.x(), h))
            p.setPen(G.QPen(G.QColor('white'), 1.25))
            for i, color in enumerate(reversed(colors)):
                radius = 4.5 + (len(colors) - i - 1) * 3
                p.setBrush(G.QColor(color))
                p.drawEllipse(point, radius, radius)
        p.end()


class OpticalSamplingDialog(W.QDialog):
    """Only return wavelengths. The caller commits values after explicit acceptance."""

    def __init__(self, record, wavelengths, parent=None):
        super().__init__(parent)
        self.record = record
        self.setWindowTitle('按波长取值  ·  RayLab')
        self.setWindowIcon(icon('plot'))
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setStyleSheet(STYLE)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        head, line = panel('header', (15, 10, 15, 10), 9, True)
        line.addWidget(pict('plot', 21))
        line.addWidget(label('按波长取值', 16, INK, 600))
        name = label(record.name, 14, BLUE, 600)
        name.setWordWrap(True)
        line.addWidget(name, 1)
        body.addWidget(head)

        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        box, content = panel('body', (16, 11, 16, 11), 9)
        scroll.setWidget(box)
        body.addWidget(scroll, 1)
        content.addWidget(note('  ·  '.join(filter(None, ('RefractiveIndex.INFO', record.citation, record.sample)))))
        title = row()
        title.addWidget(label('折射率 n', 13, INK, 600))
        title.addStretch()
        title.addWidget(label(f'波长范围  {record.low}–{record.high} nm', 12))
        content.addLayout(title)
        self.plot = _DispersionPlot(record)
        content.addWidget(self.plot, 1)

        grid = W.QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        titles = ('通道', '波长 (nm)', '折射率 n', '消光系数 k', '吸收系数 μa (mm⁻¹)')
        for j, text in enumerate(titles):
            heading = label(text, 12)
            heading.setAlignment(Qt.AlignLeft if j == 0 else Qt.AlignCenter if j == 1 else Qt.AlignRight)
            grid.addWidget(heading, 0, j)
            if j > 1:
                grid.setColumnStretch(j, 1)
        self.inputs, self.values = {}, {}
        for i, (ch, nm) in enumerate(zip('RGB', wavelengths), 1):
            grid.addWidget(label(ch, 14, _COLORS[ch], 600), i, 0)
            spin = self.inputs[ch] = Integer()
            spin.setAccessibleName(f'{ch} 通道波长 (nm)')
            spin.setToolTip(f'输入 {record.low}–{record.high} nm 的整数，或按上下键微调。')
            spin.setRange(record.low, record.high)
            spin.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
            spin.setAlignment(Qt.AlignCenter)
            spin.setMinimumWidth(85)
            spin.setValue(nm)
            spin.valueChanged.connect(self._refresh)
            spin.lineEdit().textChanged.connect(self._validate)
            grid.addWidget(spin, i, 1)
            for j, key in enumerate(('n', 'k', 'mu_a'), 2):
                value = self.values[ch, key] = label('', 14, INK, 400, NUMBER_FONT)
                value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                grid.addWidget(value, i, j)
        content.addLayout(grid)
        self.hint = note('')
        content.addWidget(self.hint)

        foot, line = panel('foot', (14, 9, 14, 9), 9, True)
        self.reset = make_button('恢复默认波长', self._reset, 'undo', 'sub')
        self.cancel = make_button('取消', self.reject, kind='sub')
        self.apply = make_button('写入编辑区', self.accept, kind='run')
        line.addWidget(self.reset)
        line.addStretch()
        line.addWidget(self.cancel)
        line.addWidget(self.apply)
        body.addWidget(foot)
        for button in (self.reset, self.cancel, self.apply):
            button.setAutoDefault(False)
        self._refresh()
        screen = self.screen().availableGeometry()
        self.resize(min(screen.width() - 40, 630), min(screen.height() - 64, 500))

    def wavelengths(self):
        return tuple(self.inputs[ch].value() for ch in 'RGB')

    def _reset(self):
        for ch, nm in zip('RGB', DEFAULT_RGB):
            self.inputs[ch].setValue(nm)

    def _validate(self):
        # A partially typed wavelength is not the last valid spin-box value.
        self.apply.setEnabled(all(spin.hasAcceptableInput() for spin in self.inputs.values()))

    def _refresh(self):
        self.plot.markers.clear()
        missing = False
        for ch, nm in zip('RGB', self.wavelengths()):
            n, k = self.record.at(nm)
            missing |= k is None
            self.values[ch, 'n'].setText(str(round(n, 9)))
            self.values[ch, 'k'].setText('—' if k is None else f'{k:.7g}')
            self.values[ch, 'mu_a'].setText('—' if k is None else f'{absorption_mm(k, nm):.9g}')
            self.plot.markers.setdefault((nm, n), []).append(_COLORS[ch])
        self.plot.update()
        message = ('“—” 表示未提供 k，保留对应通道的吸收系数。' if missing
                   else '吸收系数由消光系数 k 换算。')
        self.hint.setText('仅写入分色折射率和可用的吸收系数。' + message + '光源和其他参数不变。')
