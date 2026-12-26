"""Local execution settings for the desktop app. No hardware IDs enter optical files."""

from ui_kit import W, Combo, INK, GREY, label, note, row, icon, divider, make_button
from compute_device import (
    MACOS,
    inventory,
    refresh_inventory,
    cpu_name,
    threads_available,
    local_settings,
    save_settings,
    driver_version,
    physical_cores,
)

LABELS = {'auto': '自动选择', 'optix': '优先 OptiX', 'cuda': '优先 CUDA', 'cpu': '多线程 CPU'}
MAC_LABELS = {'cpu': 'CPU 高精度', 'metal': 'Metal GPU 加速'}


def labels():
    return MAC_LABELS if MACOS else LABELS


def caption():
    data = local_settings()
    return labels()[data['backend']] + '    ·    计算设备…'


class DeviceDialog(W.QDialog):
    def __init__(self, result=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('计算设备   ·   RayLab')
        self.setWindowIcon(icon('chip'))
        self.setMinimumWidth(570)
        self.resize(626, 565)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(22, 18, 22, 18)
        body.setSpacing(11)
        header = row()
        header.addWidget(label('计算设备', 18, INK, 600))
        header.addStretch()
        header.addWidget(label('仅在这台电脑上生效', 12, GREY))
        body.addLayout(header)
        self.current = local_settings()
        self.mode = Combo(labels())
        self.mode.setCurrentIndex(self.mode.findData(self.current['backend']))
        self.device = Combo({})
        self.threads = W.QSpinBox()
        self.threads.setRange(0, threads_available())
        self.threads.setSpecialValueText(f'自动  ·  最多 {threads_available()} 线程')
        self.threads.setValue(self.current['threads'])
        for field in (self.mode, self.device, self.threads):
            field.setMinimumHeight(30)
            field.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)
        fields = [('后端偏好', self.mode), ('CPU 线程上限', self.threads)]
        if not MACOS:
            fields.insert(1, ('NVIDIA 显卡', self.device))
        for i, (title, field) in enumerate(fields):
            grid.addWidget(label(title, 13, INK), i, 0)
            field.setAccessibleName(title)
            grid.addWidget(field, i, 1)
        grid.setColumnStretch(1, 1)
        body.addLayout(grid)
        self.policy = note('')
        self.policy.setMinimumHeight(42)
        body.addWidget(self.policy)
        body.addWidget(divider())
        h = row()
        h.addWidget(label('硬件检测', 14, INK, 600))
        h.addStretch()
        h.addWidget(make_button('重新检测', self.refresh, kind='sub'))
        body.addLayout(h)
        count = physical_cores()
        cores = f'{count} 核心  /  ' if count else ''
        body.addWidget(
            label(cpu_name() + '    ·    ' + cores + f'{threads_available()} 个逻辑处理器', 13, INK)
        )
        self.status = note('')
        self.status.setMinimumHeight(51)
        body.addWidget(self.status)
        self.last = note('')
        if result:
            self.last.setText(
                '上次求解    '
                + result['backend']
                + '\n'
                + f"{result['total_rays']:,} 条光线   /   {result['seconds']:.3f} s   /   "
                + f"{result['total_rays']/max(.000001,result['seconds'])/1e6:.2f} 百万条/秒"
            )
        else:
            self.last.setText('尚无本次工程的追迹记录。')
        body.addWidget(self.last)
        self.estimate = note('')
        self.estimate.setMinimumHeight(21)
        body.addWidget(self.estimate)
        self.result = result
        self.project = getattr(parent, 'project', None)
        self.previous = getattr(parent, 'cfg', None)
        self.threads.valueChanged.connect(self.update_policy)
        body.addStretch()
        hint = '保存后按 ⌘R 重新求解。设备偏好用于装配追迹，基础算例仍使用 CPU。' if MACOS else (
            '每次仅使用一张显卡。切换后按 F5 重新求解，原有采样数和光学设置保持不变。')
        body.addWidget(note(hint, True))
        buttons = row()
        buttons.addWidget(make_button('恢复默认' if MACOS else '恢复自动', self.reset, kind='sub'))
        buttons.addStretch()
        buttons.addWidget(make_button('取消', self.reject, kind='sub'))
        buttons.addWidget(make_button('保存设置', self.save, 'check', 'run'))
        body.addLayout(buttons)
        self.detect(inventory())
        self.mode.currentIndexChanged.connect(self.update_policy)
        self.device.currentIndexChanged.connect(self.update_policy)
        self.update_policy()

    def refresh(self):
        self.detect(refresh_inventory())

    def detect(self, devices):
        requested = self.device.currentData() if self.device.count() else self.current['device']
        self.cards, self.problem = devices
        self.driver = driver_version() if self.cards else ''
        self.device.blockSignals(True)
        self.device.clear()
        self.device.addItem('自动选择可用显卡', -1)
        if not MACOS:
            for card in self.cards:
                self.device.addItem(
                    f"#{card['index']}   {card['name']}   /   {card['memory']/2**30:.1f} GiB", card['index']
                )
        if requested >= 0 and self.device.findData(requested) < 0:
            self.device.addItem(f'#{requested}    当前不可用', requested)
        self.device.setCurrentIndex(self.device.findData(requested))
        self.device.blockSignals(False)
        self.update_policy()

    def reset(self):
        self.mode.setCurrentIndex(0)
        self.device.setCurrentIndex(0)
        self.threads.setValue(0)

    def update_policy(self, *args):
        mode = self.mode.currentData()
        self.device.setEnabled(mode != 'cpu' and bool(self.cards))
        self.policy.setText(
            {
                'auto': '优先使用 OptiX。若无法运行，将尝试 CUDA，再自动切换至多线程 CPU。',
                'optix': '只尝试 OptiX 加速。设备或驱动不可用时，自动使用 CPU。',
                'cuda': '跳过 OptiX，直接使用 CUDA 加速。CUDA 不可用时自动使用 CPU。',
                'metal': '使用 Metal 单精度追迹（测试版）。若设备自检未通过或追迹失败，将切换至 CPU 高精度模式。',
                'cpu': ('使用多线程 CPU 双精度计算，推荐用于精度复核。线程数会根据光线规模和内存占用自动限制。'
                        if MACOS else '只使用本机 CPU。线程数按光线规模和接收面内存占用自动限制。'),
            }[mode]
        )
        active = [c for c in self.cards if self.device.currentData() in (-1, c['index'])]
        if MACOS:
            if active:
                msg = f"{active[0]['name']}    ·    Metal 自检通过"
            else:
                msg = 'Metal 不可用，将使用 CPU 高精度模式。\n' + self.problem[:110]
        elif active:
            c = max(active, key=lambda x: (x['cc'], x['memory']))
            msg = f"{c['name']}    ·    {c['memory']/2**30:.1f} GiB    ·    计算能力 {c['cc']/10:.1f}"
            msg += '\n' + (
                '可尝试 OptiX 和 CUDA，实际可用性取决于驱动。'
                if c['cc'] >= 75
                else (
                    '可尝试 CUDA，实际可用性取决于驱动。'
                    if c['cc'] >= 60
                    else '当前内核不支持此设备，将使用 CPU。'
                )
            )
        else:
            msg = '未检测到可用的 NVIDIA 显卡，将使用多线程 CPU。'
        if active and self.driver:
            msg = msg.replace('\n', f'    ·    驱动 {self.driver}\n', 1)
        self.status.setText(msg)
        # Only extrapolate from an actual solve on a matching backend and scene.
        text = '下次预计用时需要同一场景及设备的运行记录。'
        if self.result and self.project and self.previous:
            result = self.result
            last = result.get('compute_backend')
            key = self.device.currentData()
            compatible = (
                mode == last
                or mode == 'auto'
                and self.current == dict(backend=mode, device=key, threads=self.threads.value())
            )
            if last == 'cpu':
                compatible &= (self.threads.value() or threads_available()) == result['cpu_threads']
            else:
                compatible &= key in (-1, result.get('gpu_device')) and bool(active)

            def optical(cfg):
                return {k: v for k, v in cfg.items() if k not in ('seed', 'rays')}

            if compatible and optical(self.project) == optical(self.previous):
                seconds = result['seconds'] * self.project['rays'] / self.previous['rays']
                text = f'同工况预计约 {seconds:.2f} 秒，按上次总耗时和光线数估算。'
        self.estimate.setText(text)
        self.status.setToolTip(self.problem)

    def save(self):
        try:
            save_settings(
                dict(
                    backend=self.mode.currentData(),
                    device=self.device.currentData(),
                    threads=self.threads.value(),
                )
            )
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(self, '无法保存计算设置', str(exc))
            return
        self.accept()
