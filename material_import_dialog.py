"""Review validated materials before merging them into the personal library."""
from pathlib import Path

from ui_kit import (C, G, W, Qt, BLUE, GOLD, GREEN, INK, STYLE, Combo, icon,
                    label, make_button, panel, pict, small_label)


_KINDS = {'glass': '透光', 'opaque': '不透光', 'ignore': '忽略'}


def _summary(entry):
    if entry['kind'] == 'ignore':
        return '不参与光线追迹'
    if entry['kind'] == 'glass':
        parts = [f"n {entry['ior']:g}", f"μa {entry['mu_a']:g}", f"μs {entry['mu_s']:g}"]
    else:
        parts = [f"反射率 {entry['rho']:.5g}", f"镜面占比 {entry['specular']:.5g}"]
    if entry.get('roughness'):
        parts.append(f"粗糙度 {entry['roughness']:g}°")
    if 'optical_ref' in entry:
        parts.append('RGB ' + '/'.join(map(str, entry['optical_ref']['rgb_nm'])) + ' nm')
    elif entry.get('spectral'):
        parts.append('分色覆盖')
    if entry.get('curve'):
        parts.append('散射曲线')
    return '  ·  '.join(parts)


class MaterialImportDialog(W.QDialog):
    def __init__(self, incoming, personal, filename, parent=None):
        super().__init__(parent)
        self.incoming = incoming
        self.conflicts = incoming.keys() & personal.keys()
        self.setWindowTitle('导入材料预览   ·   RayLab')
        self.setWindowIcon(icon('material'))
        self.setStyleSheet(STYLE)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        header, line = panel('header', (14, 10, 14, 10), 9, True)
        line.addWidget(pict('import', 22))
        line.addWidget(label('导入到个人材料库', 16, INK, 600))
        source = small_label(Path(filename).name)
        source.setToolTip(str(filename))
        line.addWidget(source, 1)
        body.addWidget(header)

        toolbar, line = panel('body', (14, 8, 14, 8), 8, True)
        self.all_button = make_button('全选', lambda: self._select_all(True), kind='sub')
        self.none_button = make_button('全不选', lambda: self._select_all(False), kind='sub')
        line.addWidget(self.all_button)
        line.addWidget(self.none_button)
        self.count = label('', 13, BLUE, 600)
        line.addWidget(self.count)
        line.addStretch()
        body.addWidget(toolbar)

        self.table = table = W.QTableWidget(len(incoming), 4)
        table.setAccessibleName('勾选要导入的材料')
        table.setHorizontalHeaderLabels(['材料名称', '类型', '通用参数', '个人库状态'])
        table.setStyleSheet('QTableWidget::item {padding: 0 6px;}')
        for column in (0, 2):
            table.horizontalHeaderItem(column).setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        table.setShowGrid(False)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(32)
        table.setColumnWidth(0, 178)
        table.setColumnWidth(1, 78)
        table.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.Stretch)
        table.setColumnWidth(3, 101)
        for i, (name, entry) in enumerate(incoming.items()):
            known = name in self.conflicts
            status = '同名' if known else '新增'
            for j, value in enumerate((name, _KINDS[entry['kind']], _summary(entry), status)):
                item = W.QTableWidgetItem(value)
                item.setToolTip(value)
                if j in (1, 3):
                    item.setTextAlignment(Qt.AlignCenter)
                if j == 0:
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked)
                elif j == 3:
                    item.setForeground(G.QColor(GOLD if known else GREEN))
                    if known:
                        item.setToolTip('个人库已有材料  ·  ' + _summary(personal[name]))
                table.setItem(i, j, item)
        body.addWidget(table, 1)
        info, line = panel('body', (14, 5, 14, 5), 8, True)
        line.addWidget(label('μa、μs 的单位为 mm⁻¹，μs 为 3‰ 添加量下的参考值。', 12))
        body.addWidget(info)

        policy, line = panel('subbar', (14, 9, 14, 9), 8, True)
        line.addWidget(label('同名材料', 13, INK, 600))
        self.policy = Combo({'copy': '保留两份', 'skip': '跳过同名', 'replace': '覆盖个人库中的同名材料'})
        self.policy.setAccessibleName('同名材料处理方式')
        self.policy.setMinimumWidth(188)
        line.addWidget(self.policy)
        self.hint = small_label('', 12, GOLD)
        line.addWidget(self.hint, 1)
        body.addWidget(policy)
        policy.setVisible(bool(self.conflicts))

        footer, line = panel('foot', (14, 9, 14, 9), 9, True)
        self.status = label('', 13, INK)
        line.addWidget(self.status, 1)
        self.cancel = make_button('取消', self.reject, kind='sub')
        self.apply = make_button('导入', self.accept, 'import', 'run')
        self.apply.setMinimumWidth(115)
        line.addWidget(self.cancel)
        line.addWidget(self.apply)
        body.addWidget(footer)
        for button in (self.all_button, self.none_button, self.cancel, self.apply):
            button.setAutoDefault(False)
        table.itemChanged.connect(self._refresh)
        self.policy.currentIndexChanged.connect(self._refresh)
        self._refresh()
        self.setMinimumSize(550, 315)
        screen = self.screen().availableGeometry()
        self.resize(min(screen.width() - 48, 805), min(screen.height() - 75, 490))

    def _select_all(self, checked):
        with C.QSignalBlocker(self.table):
            for i in range(self.table.rowCount()):
                self.table.item(i, 0).setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self._refresh()

    def selected_entries(self):
        return {name: data for i, (name, data) in enumerate(self.incoming.items())
                if self.table.item(i, 0).checkState() == Qt.Checked}

    def conflict_policy(self):
        return self.policy.currentData()

    def _refresh(self):
        selected = self.selected_entries()
        n = len(selected)
        same = len(self.conflicts.intersection(selected))
        self.count.setText(f'已选 {n} / {len(self.incoming)} 项')
        self.all_button.setEnabled(n < len(self.incoming))
        self.none_button.setEnabled(n > 0)
        self.policy.setEnabled(bool(same))
        mode = self.conflict_policy()
        self.hint.setText({
            'copy': '自动为导入的同名材料添加后缀。',
            'skip': '只导入个人库中没有的材料。',
            'replace': '覆盖后无法撤销，已有工程不受影响。',
        }[mode] if same else '已选材料中没有同名项。')
        total = n - same if mode == 'skip' else n
        action = {'copy': '另存', 'skip': '跳过', 'replace': '覆盖'}[mode]
        self.status.setText(f'新增 {n - same} 项  ·  同名{action} {same} 项' if n else '请勾选要导入的材料')
        self.apply.setText(f'导入 {total} 项')
        self.apply.setEnabled(total > 0)

    def accept(self):
        if self.apply.isEnabled():
            super().accept()
