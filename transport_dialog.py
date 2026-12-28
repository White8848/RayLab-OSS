"""Non-destructive editing of nested media, contact pairs and extra detectors."""
from copy import deepcopy
from itertools import combinations
import math
import re

import numpy as np

from transport_config import (
    before_screen, check_transport, incident_faces, incident_limit, is_surface, move_screen_outside,
    screen_conflict, set_incident_faces, watch_name,
)
from ui_kit import W, Qt, Combo, STYLE, INK, BLUE, GOLD, divider, label, note, panel, row, make_button, icon


def _button(text, action, glyph=None, kind='sub'):
    button = make_button(text, action, glyph, kind)
    button.setAutoDefault(False)
    return button


def _combo(options, value, title):
    box = Combo(options)
    box.setAccessibleName(title)
    box.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
    box.setMinimumWidth(76)
    if value is not None:
        # Leave obsolete references visible, so a user can repair the project.
        if box.findData(value) < 0:
            box.addItem(f'无效选项  {value}', value)
        box.setCurrentIndex(box.findData(value))
    box.setToolTip(box.currentText())
    box.currentTextChanged.connect(box.setToolTip)
    return box


def _entry(value, title):
    field = W.QLineEdit(str(value))
    field.setAccessibleName(title)
    field.setMinimumWidth(72)
    field.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
    return field


def _table(headers, title, actions=False):
    table = W.QTableWidget(0, len(headers))
    table.setAccessibleName(title)
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(36)
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    if actions:
        table.horizontalHeader().setSectionResizeMode(len(headers)-1, W.QHeaderView.Fixed)
        table.setColumnWidth(len(headers)-1, 64)
    table.setSelectionMode(W.QAbstractItemView.NoSelection)
    table.setFocusPolicy(Qt.NoFocus)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
    return table


def _append(table, cells, removable=False, *, first=False):
    i = 0 if first else table.rowCount()
    table.insertRow(i)
    for j, cell in enumerate(cells):
        table.setCellWidget(i, j, cell)
    if removable:
        last = len(cells)
        def remove():
            # Row numbers shift when an earlier record is removed.
            for r in range(table.rowCount()):
                if table.cellWidget(r, last) is button:
                    table.removeRow(r)
                    break
        button = _button('移除', remove, kind='mini')
        table.setCellWidget(i, last, button)


def picked_face(cfg, parts, index, triangle):
    """Resolve a viewport hit to a real CAD face for either selection mode."""
    if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
            or not 0 <= index < min(len(parts), len(cfg['materials']))):
        raise ValueError('所选零件超出范围，请重新选面。')
    index = int(index)
    if cfg['materials'][index]['kind'] == 'ignore':
        raise ValueError('已忽略的零件不参与追迹，请先修改零件的材料类型。')
    part = parts[index]
    if (isinstance(triangle, bool) or not isinstance(triangle, (int, np.integer))
            or not 0 <= triangle < len(part['mesh'])):
        raise ValueError('请点击真实的零件表面，虚拟剖面不能用作接收器。')
    ids = np.asarray(part.get('face_ids'))
    if ids.shape != (len(part['mesh']),) or ids.dtype.kind not in 'iu':
        raise ValueError('当前网格缺少有效的 CAD 面号，请重新导入 STEP 文件。')
    fid = int(ids[triangle])
    if fid < 0:
        raise ValueError('所选位置是网格修补面，请点击原始 CAD 面。')
    return dict(part=index, id=fid), np.flatnonzero(ids == fid)


def _check_receiver_edit(original, edited, parts):
    """Allow progressive unbinding while other existing maps still cross the screen."""
    old, remaining = incident_faces(original), incident_faces(edited)
    if (len(remaining) < len(old) and all(f in old for f in remaining)
            and edited.get('aux_screen') == original.get('aux_screen')):
        conflict = screen_conflict(edited, parts, remaining)
        if conflict:
            # Validate every other constraint on a temporary copy. Only the user's
            # removals are committed. The real screen still gates saving and tracing.
            edited = dict(edited)
            move_screen_outside(edited, conflict)
    check_transport(edited, parts)


class FaceReceiverDialog(W.QDialog):
    """Bind a picked mesh triangle's entire original CAD face to the solver."""

    def __init__(self, cfg, parts, index, triangle, parent=None):
        super().__init__(parent)
        self.spec, self.indices = picked_face(cfg, parts, index, triangle)
        index, fid = self.spec['part'], self.spec['id']
        part = parts[index]
        self.cfg, self.parts = deepcopy(cfg), parts
        watched = cfg.get('watch_faces', [])
        def find_face(records):
            return next((k for k, item in enumerate(records)
                         if item['part'] == index and item['id'] == fid), None)
        self._watch = find_face(watched)
        current = incident_faces(cfg)
        self._incident = find_face(current)
        bound = self._incident is not None
        self._existing = self._watch is not None or bound

        self.setWindowTitle('设置面接收器   ·   RayLab')
        self.setWindowIcon(icon('target'))
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(480)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(9)
        title = watch_name(index, fid)
        top = row()
        top.addWidget(label(title, 16, INK, 600))
        top.addStretch()
        top.addWidget(label(f'{len(self.indices):,} 个三角片', 12))
        layout.addLayout(top)
        part_name = label('', 13, BLUE)
        part_name.setText(part_name.fontMetrics().elidedText(part['name'], Qt.ElideMiddle, 430))
        part_name.setToolTip(part['name'])
        layout.addWidget(part_name)
        layout.addWidget(divider())

        self.flux = W.QCheckBox('光通量与表面吸收量（lm）')
        full = self._watch is None and len(watched) >= 512
        self.flux.setEnabled(not full)
        self.flux.setChecked(self._watch is not None or (not self._existing and not full))
        layout.addWidget(self.flux)
        layout.addWidget(note('已达到 512 个监测面的上限，请先移除其他监测面。' if full else
                              '统计整个 CAD 面的双向入射光通量和表面吸收量，多次命中会重复累计。', full))
        if self._watch is not None:
            name = watched[self._watch]['name']
        else:
            used = {item['name'] for item in watched}
            used.add((cfg.get('aux_screen') or {}).get('name'))
            name = watch_name(index, fid, used)
        line = row()
        line.addWidget(label('监测名称'))
        self.name = _entry(name, '监测名称')
        self.name.setEnabled(self.flux.isChecked())
        self.flux.toggled.connect(self.name.setEnabled)
        line.addWidget(self.name, 1)
        layout.addLayout(line)
        layout.addWidget(divider())

        self.incident = W.QCheckBox('入射照度分布（lx）')
        self.incident.setChecked(bound)
        layout.addWidget(self.incident)
        self._conflict = screen_conflict(cfg, parts, current if bound else [*current, self.spec])
        self.screen_note = note('', True)
        self.move_screen = _button('将主屏移到外侧', self._move_screen)
        layout.addWidget(self.screen_note)
        layout.addWidget(self.move_screen)
        if self._conflict:
            self.screen_note.setText(self._conflict.message)
            self.screen_note.setToolTip(self._conflict.details)
            # The dialog may be capped at 2/3 of a small screen's height.
            # Keep the wrapped warning and both its vertical paddings visible.
            self.screen_note.ensurePolished()
            self.screen_note.setMinimumHeight(self.screen_note.heightForWidth(440))
        self.screen_note.setVisible(bool(self._conflict))
        self.move_screen.setVisible(bool(self._conflict))
        self.incident_hint = note('')
        layout.addWidget(self.incident_hint)
        self._incident_availability()
        if current and not bound:
            layout.addWidget(note(f'已设置 {len(current)} 个入射面。勾选后将新增此面并保留已有设置。'))
        elif len(current) > 1 and self._incident == 0:
            layout.addWidget(note('此面是当前主面。移除后，下一面将成为主面。'))
        self.status = note('取消勾选可移除对应测量。' if self._existing else '应用后重新仿真，在“接收器”页查看结果。')
        layout.addWidget(self.status)
        buttons = row()
        buttons.addStretch()
        buttons.addWidget(_button('取消', self.reject))
        buttons.addWidget(_button('应用设置', self.accept, 'check', 'run'))
        layout.addLayout(buttons)

    def _incident_availability(self):
        # Reuse the solver's geometry constraints. A previously bound face must
        # remain removable if the user has since changed the axis or screen.
        cfg = self.cfg
        bound = self._incident is not None
        self.incident.setEnabled(True)
        try:
            check_transport(dict(cfg, incident_face=self.spec, extra_incident_faces=[],
                                 watch_faces=[], aux_screen=None), self.parts)
            limit = incident_limit(cfg['pixels'])
            if not bound and len(incident_faces(cfg)) >= limit:
                raise ValueError(f'当前分辨率最多支持 {limit} 个入射面。请先移除其他入射面或降低分辨率。')
        except ValueError as exc:
            self.incident.setEnabled(bound)
            if self._conflict and (self.spec['part'], self.spec['id']) in self._conflict.faces:
                text = '可移除本面，或调整主屏以保留照度测量。' if bound else '调整主屏后可启用照度测量。'
            else:
                text = str(exc)
            self.incident_hint.setStyleSheet(f'font-size:12px;color:{GOLD};')
            self.incident_hint.setText(text)
        else:
            if not self._existing:
                self.incident.setChecked(True)
            axis = 'XYZ'.index(cfg['axis'][1])
            z = np.asarray(self.parts[self.spec['part']]['mesh'])[self.indices, :, axis]
            if is_surface(float(z.min()), float(z.max())):
                text = ('在三维模型上查看照度云图。按网格面元的实际面积计算，累计双向入射和多次命中，'
                        '不受主屏投影范围限制。此面不支持二维图、剖面或 LightTools 对标。')
            else:
                text = f"记录沿 {cfg['axis']} 落在主屏投影范围内的光，可查看三维云图、二维图和剖面。"
            self.incident_hint.setStyleSheet('')
            self.incident_hint.setText(text)

    def _move_screen(self):
        conflict = self._conflict
        move_screen_outside(self.cfg, conflict)
        self._conflict = None
        self.screen_note.hide()
        self.move_screen.hide()
        self._incident_availability()
        self.status.setText(f'应用后主屏将移至 {"XYZ"[conflict.axis]} = {conflict.target:.9g} mm。')
        self.adjustSize()

    def values(self):
        result = deepcopy(self.cfg)
        if self.flux.isChecked():
            watched = result.setdefault('watch_faces', [])
            if self._watch is None:
                if len(watched) >= 512:
                    raise ValueError('监测面数量不能超过 512 个。')
                watched.append(dict(self.spec, name=self.name.text().strip()))
            else:
                watched[self._watch]['name'] = self.name.text().strip()
        elif self._watch is not None:
            del result['watch_faces'][self._watch]
        if self.incident.isChecked() != (self._incident is not None):
            faces = incident_faces(result)
            if self.incident.isChecked():
                faces.append(self.spec.copy())
            else:
                del faces[self._incident]
            set_incident_faces(result, faces)
        if not self._existing and not (self.flux.isChecked() or self.incident.isChecked()):
            raise ValueError('请至少选择一项测量。')
        _check_receiver_edit(self.cfg, result, self.parts)
        return result

    def accept(self):
        try:
            self.values()
        except ValueError as exc:
            self.status.setStyleSheet(f'font-size:12px;color:{GOLD};')
            self.status.setText(str(exc))
            self.status.setMinimumHeight(self.status.heightForWidth(440))
            return
        super().accept()


class TransportDialog(W.QDialog):
    """The caller owns parts and cfg. Only return a validated deep copy."""

    def __init__(self, cfg, parts, parent=None):
        super().__init__(parent)
        self.setWindowTitle('光学传输设置   ·   RayLab')
        self.setWindowIcon(icon('ray'))
        self.setStyleSheet(STYLE)
        self.setMinimumSize(690, 480)
        self.resize(860, 640)
        self.cfg = deepcopy(cfg)
        self.parts = parts
        self.active = {i: f"{i}  ·  {p['name']}" for i,p in enumerate(parts)
                       if cfg['materials'][i]['kind'] != 'ignore'}
        self.glass = {i:s for i,s in self.active.items() if cfg['materials'][i]['kind'] == 'glass'}
        self.face_parts = {i:s for i,s in self.active.items() if parts[i].get('face_ids') is not None
                           and np.any(np.asarray(parts[i]['face_ids']) >= 0)}
        self._face_ids = {}
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head, line = panel('header', (16, 12, 16, 12), 12, True)
        line.addWidget(label('光学传输设置', 16, INK, 600))
        line.addStretch()
        line.addWidget(label(f"接收轴 {cfg['axis']}    ·    {len(parts)} 个零件    ·    零件号与面号从 0 开始", 12))
        outer.addWidget(head)
        self.tabs = W.QTabWidget()
        self.tabs.setDocumentMode(True)
        outer.addWidget(self.tabs, 1)
        self._media_tab()
        self._contacts_tab()
        self._receivers_tab()
        foot, line = panel('foot', (16, 9, 16, 9), 10, True)
        self.status = label('应用后请重新追迹。', 12, BLUE)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        line.addWidget(self.status, 1)
        line.addWidget(_button('取消', self.reject))
        self.apply = _button('应用设置', self.accept, 'check', 'run')
        line.addWidget(self.apply)
        outer.addWidget(foot)

    def _page(self, title, glyph):
        frame, layout = panel('body', (16, 12, 16, 12), 10)
        self.tabs.addTab(frame, icon(glyph), title)
        return layout

    def _media_tab(self):
        page = self._page('介质与界面', 'material')
        page.addWidget(note('外层介质指包围当前实体的透明零件。例如芯片埋在胶体内时，为芯片选择胶体。'
                            '光线起始介质在光源设置中指定。'))
        self.media = _table(['零件', '外层介质', '透射界面'], '介质与界面')
        self.parents, self.interfaces = {}, {}
        for i, text in self.active.items():
            m = self.cfg['materials'][i]
            choices = {-1: '空气'}
            choices.update((j, s) for j,s in self.glass.items() if i != j)
            self.parents[i] = _combo(choices, m.get('parent', -1), f'零件 {i} 的外层介质')
            if i in self.glass:
                mode = _combo({'fresnel': '菲涅耳反射与折射', 'ideal': '理想折射，保留全反射'},
                              m.get('interface', 'fresnel'), f'零件 {i} 的界面')
                self.interfaces[i] = mode
            else:
                mode = label('  不透光')
            name = label('  ' + text, 13, INK)
            name.setToolTip(text)
            _append(self.media, [name, self.parents[i], mode])
        page.addWidget(self.media, 1)
        page.addWidget(note('理想折射在未达到全反射条件时全部透射。菲涅耳模式按入射角和折射率计算反射。'
                            '外层介质的设置不会移动零件，请核对实体的实际包含关系。'))

    def _contacts_tab(self):
        page = self._page('接触对', 'cube')
        bar = row()
        bar.addWidget(label('共面接触的两个零件', 14, INK, 600))
        bar.addStretch()
        self.add_contact = _button('添加接触对', self._new_contact)
        self.add_contact.setEnabled(bool(self.glass) and len(self.active) > 1)
        bar.addWidget(self.add_contact)
        page.addLayout(bar)
        self.contacts = _table(['零件 A', '零件 B', '边界条件', '操作'], '接触对', True)
        page.addWidget(self.contacts, 1)
        for link in self.cfg.get('contacts', []):
            self._contact_row(link)
        page.addWidget(note('至少一方须为透光零件。空气边界先按空气侧条件判断全反射，直接接触按相邻材料处理。'
                            '有实际间隙的零件由几何距离决定传播，无需添加接触对。'))

    def _contact_row(self, link):
        choices = {'air': '空气边界', 'bonded': '直接接触'}
        _append(self.contacts, [_combo(self.active, link['a'], '接触零件 A'),
                                _combo(self.active, link['b'], '接触零件 B'),
                                _combo(choices, link['mode'], '边界条件')], True)

    def _new_contact(self):
        used = {tuple(sorted((link['a'], link['b']))) for link in self._links()}
        for a,b in combinations(self.active, 2):
            if (a,b) not in used and (a in self.glass or b in self.glass):
                self._contact_row(dict(a=a, b=b, mode='air'))
                self.contacts.scrollToBottom()
                return
        self._error('可选接触对已全部列出。')

    def _links(self):
        for i in range(self.contacts.rowCount()):
            yield {key:self.contacts.cellWidget(i,j).currentData()
                   for j,key in enumerate(('a','b','mode'))}

    def _faces(self, part):
        if part not in self.face_parts:
            return {}
        if part not in self._face_ids:
            ids = np.unique(self.parts[part]['face_ids'])
            self._face_ids[part] = {int(i): f'面 {i}' for i in ids if i >= 0}
        return self._face_ids[part]

    def _incident_options(self):
        """Group the mesh once per part instead of scanning it for each candidate face."""
        axis = 'XYZ'.index(self.cfg['axis'][1])
        options = {}
        for i in self.face_parts:
            part = self.parts[i]
            ids, group = np.unique(part['face_ids'], return_inverse=True)
            z = np.asarray(part['mesh'])[:, :, axis]
            low, high = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)
            np.minimum.at(low, group, z.min(axis=1))
            np.maximum.at(high, group, z.max(axis=1))
            valid = (ids >= 0) & before_screen(self.cfg, low, high)
            if valid.any():
                surface = is_surface(low[valid], high[valid])
                options[i] = {int(fid): f"面 {fid}  ·  {'三维表面' if local else '主屏投影'}"
                              for fid, local in zip(ids[valid], surface)}
        return options

    def _selectors(self, spec, incident=False):
        choices = self.incident_parts if incident else self.face_parts
        def faces(i):
            return self.incident_choices.get(i, {}) if incident else self._faces(i)
        part = _combo(choices, spec.get('part'), '接收零件')
        face = _combo(faces(part.currentData()), spec.get('id'), 'CAD 面号')
        if (incident and spec.get('id') not in faces(part.currentData())
                and spec.get('id') in self._faces(part.currentData())):
            conflict = screen_conflict(self.cfg, self.parts, [spec])
            if conflict:
                face.setItemText(face.currentIndex(), f"面 {spec['id']}  ·  与主屏冲突")
                face.setToolTip(conflict.details)

        def refresh():
            face.clear()
            for fid, text in faces(part.currentData()).items():
                face.addItem(text, fid)
        part.currentIndexChanged.connect(refresh)
        return part, face

    def _receivers_tab(self):
        page = self._page('接收与监测', 'target')
        page.setSpacing(6)
        self.incident_choices = self._incident_options()
        self.incident_parts = {i: self.face_parts[i] for i in self.incident_choices}
        self.max_incident = incident_limit(self.cfg['pixels'])
        top = row()
        top.addWidget(label('入射照度分布  (lx)', 14, INK, 600))
        self.incident_count = label('', 12, BLUE)
        top.addWidget(self.incident_count)
        top.addStretch()
        self.copy_roi = _button('添加当前评价面', self._use_roi)
        self.add_incident = _button('添加入射面', self._new_incident)
        top.addWidget(self.copy_roi)
        top.addWidget(self.add_incident)
        page.addLayout(top)
        self.incidents = _table(['零件', 'CAD 面号', '主面', '操作'], '入射照度面', True)
        self.incidents.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.Fixed)
        self.incidents.setColumnWidth(2, 90)
        self.incidents.setMinimumHeight(72)
        page.addWidget(self.incidents, 1)
        for item in incident_faces(self.cfg):
            self._incident_row(item)
        self.incidents.model().rowsRemoved.connect(self._sync_incidents)
        self._sync_incidents()
        page.addWidget(note('主屏须在所有接收面外侧并留有间距。斜面和曲面按实际面积统计双向入射，在三维模型上查看。'
                            '垂直接收轴的平面另有二维图和剖面，设为主面后可用于 LightTools 对标。'))
        bar = row()
        bar.addWidget(label('监测面  ·  光通量 (lm)', 14, INK, 600))
        bar.addStretch()
        self.add_watch = _button('添加监测面', self._new_watch)
        self.add_watch.setEnabled(bool(self.face_parts))
        bar.addWidget(self.add_watch)
        page.addLayout(bar)
        self.watch = _table(['名称', '零件', 'CAD 面号', '操作'], '监测面', True)
        self.watch.setMinimumHeight(72)
        page.addWidget(self.watch, 1)
        for item in self.cfg.get('watch_faces', []):
            self._watch_row(item)
        saved = self.cfg.get('aux_screen') or {}
        main = self.cfg['detector']
        xyz = list(main)
        axis = self.cfg['axis']
        xyz['XYZ'.index(axis[1])] += 10. if axis[0] == '+' else -10.
        self.aux = W.QCheckBox('启用辅助屏')
        self.aux.setChecked(bool(saved))
        self.aux_name = _entry(saved.get('name', '辅助屏'), '辅助屏名称')
        self.aux_coords = [_entry(x, '辅助屏中心 ' + key)
                           for key,x in zip('XYZ', saved.get('center', xyz))]
        self.aux_width = _entry(saved.get('width', self.cfg['width']), '辅助屏边长')
        line = row()
        line.addWidget(self.aux)
        line.addWidget(self.aux_name, 2)
        line.addWidget(label('边长', 12, INK))
        self.aux_width.setAlignment(Qt.AlignRight)
        line.addWidget(self.aux_width, 1)
        line.addWidget(label('mm', 12))
        page.addLayout(line)
        line = row()
        line.addWidget(label('中心', 12, INK))
        for caption, field in zip('XYZ', self.aux_coords):
            field.setAlignment(Qt.AlignRight)
            line.addWidget(label(caption, 12, INK))
            line.addWidget(field, 1)
        line.addWidget(label('mm', 12))
        for field in (self.aux_name, *self.aux_coords, self.aux_width):
            field.setEnabled(bool(saved))
            self.aux.toggled.connect(field.setEnabled)
        page.addLayout(line)
        page.addWidget(note(f'辅助屏采用全局坐标，沿 {axis} 置于主屏外侧，假设两屏间无遮挡。辅助屏与监测面名称须唯一。'))

    def _incident_specs(self):
        return [dict(part=self.incidents.cellWidget(i, 0).currentData(),
                     id=self.incidents.cellWidget(i, 1).currentData())
                for i in range(self.incidents.rowCount())]

    def _sync_incidents(self):
        n = self.incidents.rowCount()
        self.incident_count.setText(f'{n} / {self.max_incident} 面')
        self.incident_count.setToolTip(f"每边 {self.cfg['pixels']} 像素时，最多可绑定 {self.max_incident} 个入射面。")
        self.add_incident.setEnabled(bool(self.incident_choices) and n < self.max_incident)
        roi = self.cfg.get('roi_face') or {}
        self.copy_roi.setEnabled(n < self.max_incident and self.cfg.get('roi_mode') == 'face'
                                 and roi.get('id') in self.incident_choices.get(roi.get('part'), {}))
        for i in range(min(2, n)):
            button = self.incidents.cellWidget(i, 2)
            button.setEnabled(i != 0)
            button.setText('设为主面' if i else '当前主面')
            button.setStyleSheet('' if i else f'color:{INK};font-weight:600;')

    def _incident_row(self, spec, *, first=False):
        part, face = self._selectors(spec, incident=True)
        def promote():
            for i in range(1, self.incidents.rowCount()):
                if self.incidents.cellWidget(i, 0) is part:
                    item = dict(part=part.currentData(), id=face.currentData())
                    self.incidents.removeRow(i)
                    self._incident_row(item, first=True)
                    self._sync_incidents()
                    self.incidents.scrollToTop()
                    return
        primary = _button('设为主面', promote, kind='mini')
        _append(self.incidents, [part, face, primary], True, first=first)

    def _add_incident(self, spec):
        if spec in self._incident_specs():
            self._error('此面已在入射面列表中。')
            return
        self._incident_row(spec)
        self._sync_incidents()
        self.incidents.scrollToBottom()

    def _use_roi(self):
        roi = self.cfg['roi_face']
        self._add_incident(dict(part=roi['part'], id=roi['id']))

    def _new_incident(self):
        used = {(f['part'], f['id']) for f in self._incident_specs()}
        for part, faces in self.incident_choices.items():
            for fid in faces:
                if (part, fid) not in used:
                    self._add_incident(dict(part=part, id=fid))
                    return
        self._error('可用入射面已全部列出。')

    def _watch_row(self, item):
        name = _entry(item['name'], '监测面名称')
        part, face = self._selectors(item)
        _append(self.watch, [name, part, face], True)
        # Old projects have no separate automatic-name flag. Match only the
        # generated default (including its collision suffix), never a user label.
        original = ' '.join(watch_name(item['part'], item['id']).split())
        automatic = re.fullmatch(re.escape(original) + r'(?: \(\d+\))?', ' '.join(item['name'].split()))
        generated = item['name'] if automatic else None

        def follow_binding():
            nonlocal generated
            if face.currentData() is None or name.text() != generated:
                return
            generated = watch_name(part.currentData(), face.currentData(), self._watch_names(name))
            name.setText(generated)

        # Changing part repopulates the face combo and emits this same signal.
        face.currentIndexChanged.connect(follow_binding)

    def _watch_names(self, exclude=None):
        names = {self.watch.cellWidget(i,0).text().strip() for i in range(self.watch.rowCount())
                 if self.watch.cellWidget(i,0) is not exclude}
        if self.aux.isChecked():
            names.add(self.aux_name.text().strip())
        return names

    def _new_watch(self):
        used = {(self.watch.cellWidget(i,1).currentData(), self.watch.cellWidget(i,2).currentData())
                for i in range(self.watch.rowCount())}
        for part in self.face_parts:
            for fid in self._faces(part):
                if (part,fid) not in used:
                    self._watch_row(dict(part=part, id=fid, name=watch_name(part, fid, self._watch_names())))
                    self.watch.scrollToBottom()
                    return
        self._error('所有可选面都已列入监测。')

    def _error(self, message):
        self.status.setStyleSheet(f'font-size:12px;color:{GOLD};')
        self.status.setText(message)

    def values(self):
        result = deepcopy(self.cfg)
        for i, box in self.parents.items():
            material = result['materials'][i]
            if box.currentData() != material.get('parent', -1):
                material['parent'] = box.currentData()
            if i in self.interfaces:
                value = self.interfaces[i].currentData()
                if value != material.get('interface', 'fresnel'):
                    material['interface'] = value
        links = list(self._links())
        watched = [dict(name=self.watch.cellWidget(i,0).text().strip(),
                        part=self.watch.cellWidget(i,1).currentData(), id=self.watch.cellWidget(i,2).currentData())
                   for i in range(self.watch.rowCount())]
        if links or 'contacts' in result:
            result['contacts'] = links
        if watched or 'watch_faces' in result:
            result['watch_faces'] = watched
        # Retain optional names on existing CAD faces, including after reordering.
        saved = {(f['part'], f['id']): f for f in incident_faces(result)}
        set_incident_faces(result, [saved.get((f['part'], f['id']), f) for f in self._incident_specs()])
        if self.aux.isChecked():
            try:
                coords = [float(field.text()) for field in self.aux_coords]
                width = float(self.aux_width.text())
                if not all(math.isfinite(value) for value in [*coords, width]):
                    raise ValueError
            except ValueError:
                raise ValueError('辅助屏坐标和边长须输入有限数值，单位 mm。') from None
            result['aux_screen'] = dict(name=self.aux_name.text().strip(), center=coords, width=width)
        else:
            result.pop('aux_screen', None)
        _check_receiver_edit(self.cfg, result, self.parts)
        return result

    def accept(self):
        try:
            self.values()
        except ValueError as exc:
            self._error(str(exc))
            return
        super().accept()
