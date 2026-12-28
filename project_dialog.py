"""New project and first-use actions in the assembly workbench."""

from pathlib import PureWindowsPath

from desktop_ui import shortcut_hint
from ui_kit import C, Qt, W, BLUE, GREY, INK, icon, label, make_button, pict, row


def project_prompt(parent, title, message, *, kind='error', details=''):
    """Return a QDialogButtonBox role. Closing the dialog never authorizes a write."""
    dialog = W.QDialog(parent)
    dialog.setWindowTitle(title + '   ·   RayLab')
    dialog.setFixedWidth(450)
    layout = W.QVBoxLayout(dialog)
    layout.setContentsMargins(22, 20, 22, 18)
    layout.setSpacing(14)
    header = row()
    header.addWidget(pict('save' if kind == 'save' else 'warn', 22))
    header.addWidget(label(title, 16, INK, 600), 1)
    layout.addLayout(header)
    text = label(message, 13, INK)
    text.setWordWrap(True)
    text.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(text)
    buttons = row()
    if details:
        trace = W.QPlainTextEdit(details)
        trace.setReadOnly(True)
        trace.hide()
        layout.addWidget(trace)
        toggle = make_button('详细信息', kind='sub')
        toggle.setCheckable(True)
        toggle.setAutoDefault(False)
        toggle.toggled.connect(trace.setVisible)
        toggle.toggled.connect(dialog.adjustSize)
        buttons.addWidget(toggle)
    buttons.addStretch()
    choices = W.QDialogButtonBox
    actions, default = {
        'save': ([('不保存', choices.Discard), ('取消', choices.Cancel), ('保存', choices.Save)], choices.Save),
        'overwrite': ([('覆盖', choices.Yes), ('取消', choices.Cancel)], choices.Cancel),
        'delete': ([('删除', choices.Yes), ('取消', choices.Cancel)], choices.Cancel),
        'discard': ([('放弃修改', choices.Discard), ('继续编辑', choices.Cancel)], choices.Cancel),
        'error': ([('知道了', choices.Ok)], choices.Ok),
    }[kind]
    for caption, answer in actions:
        button = make_button(caption, lambda _, value=answer: dialog.done(value),
                             kind='run' if answer == default else 'sub')
        button.setMinimumWidth(76)
        button.setAutoDefault(False)
        if answer == default:
            button.setDefault(True)
            button.setFocus()
        buttons.addWidget(button)
    layout.addLayout(buttons)
    try:
        return dialog.exec_()
    finally:
        dialog.deleteLater()


class NewProjectDialog(W.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('新建工程   ·   RayLab')
        self.setMinimumWidth(460)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(10)
        layout.addWidget(label('新建光学工程', 18, INK, 600))
        layout.addSpacing(4)
        caption = label('工程名称', 13, INK, 600)
        layout.addWidget(caption)
        self.name = W.QLineEdit('未命名工程')
        self.name.setMaxLength(100)
        self.name.setMinimumHeight(32)
        self.name.setAccessibleName(caption.text())
        caption.setBuddy(self.name)
        layout.addWidget(self.name)
        self.message = label('', 12)
        layout.addWidget(self.message)
        layout.addSpacing(4)
        layout.addWidget(label('起始模型', 13, INK, 600))
        options = W.QButtonGroup(self)
        self.options = options
        for key, title, symbol, hint in [
            ('blank', '空白工程', 'new', '先设置光源和接收器，导入模型后运行仿真。'),
            ('plate', '透光平板', 'material', '观察光线穿过 2 mm 透明平板后的分布。'),
            ('mirror', '45° 反射镜', 'ray', '观察镜面反射光路和入射照度。'),
        ]:
            button = W.QPushButton()
            button.setProperty('template', key)
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setAccessibleName(title)
            button.setAccessibleDescription(hint)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet("""
                QPushButton {background:#ffffff; border:1px solid #d2dce8; border-radius:6px;}
                QPushButton:hover {border-color:#84addb; background:#f7faff;}
                QPushButton:checked {border-color:#2272cf; background:#eef6ff;}
                QPushButton:focus {border:2px solid #2272cf;}
            """)
            line = W.QHBoxLayout(button)
            line.setContentsMargins(14, 9, 14, 9)
            line.setSpacing(12)
            line.addWidget(pict(symbol, 24))
            body = W.QVBoxLayout()
            body.setSpacing(3)
            body.addWidget(label(title, 14, INK, 600))
            body.addWidget(label(hint, 12, GREY))
            line.addLayout(body, 1)
            mark = pict('check', 18, BLUE)
            mark.hide()
            button.toggled.connect(mark.setVisible)
            line.addWidget(mark)
            for child in button.findChildren(W.QLabel):
                child.setAttribute(Qt.WA_TransparentForMouseEvents)
            button.setMinimumHeight(max(66, line.sizeHint().height() + 4))
            options.addButton(button)
            layout.addWidget(button)
            button.setChecked(key == 'blank')
        layout.addSpacing(8)
        buttons = row()
        buttons.addStretch()
        buttons.addWidget(make_button('取消', self.reject, kind='sub'))
        self.create = make_button('创建工程', self.accept, 'check', 'run')
        self.create.setDefault(True)
        buttons.addWidget(self.create)
        layout.addLayout(buttons)
        self.name.textChanged.connect(self.check_name)
        self.check_name()
        self.name.setFocus()
        self.name.selectAll()

    def project_name(self):
        name = self.name.text().strip()
        if name.lower().endswith(('.raylab', '.json')):
            return name.rsplit('.', 1)[0].strip()
        return name

    def check_name(self):
        name = self.project_name()
        if not name:
            message = '请输入工程名称。'
        elif (any(ch in '<>:"/\\|?*' or ord(ch) < 32 for ch in name)
              or name.endswith('.') or PureWindowsPath(name).is_reserved()):
            message = '请使用有效的文件名，不要包含路径、特殊符号或结尾的句点。'
        else:
            message = ''
        self.create.setEnabled(not message)
        self.message.setStyleSheet('font-size:12px; color:' + ('#b52d30' if message else GREY))
        self.message.setText(message or shortcut_hint('首次按 Ctrl+S 时选择保存位置，默认保存为 .raylab。'))

    def template(self):
        return self.options.checkedButton().property('template')


class StartPage(W.QFrame):
    def __init__(self, window):
        super().__init__()
        self.setObjectName('startPage')
        self.setStyleSheet("""
            QFrame#startPage {background:qlineargradient(x1:0,y1:0,x2:1,y2:1,
                stop:0 #263b52,stop:1 #152538);}
            QPushButton {background:#314d69; border:1px solid #587590; border-radius:5px;
                         color:#f4f9ff; padding:8px 12px; font-weight:500;}
            QPushButton:hover {background:#3b5f83; border-color:#87b6e6;}
            QPushButton#primary {background:#186fd4; border-color:#428fe7; font-weight:600;}
            QPushButton#primary:hover {background:#2181ed;}
            QPushButton:focus {border-color:#c3e1ff;}
            QPushButton:disabled {color:#b9cbdf; background:#354a61; border-color:#425a74;}
        """)
        layout = W.QVBoxLayout(self)
        layout.setSpacing(9)
        layout.addStretch()
        layout.addWidget(pict('logo', 38), 0, Qt.AlignCenter)
        self.title = label('', 20, '#ffffff', 600)
        layout.addWidget(self.title, 0, Qt.AlignCenter)
        self.hint = label('', 13, '#c6dbef')
        layout.addWidget(self.hint, 0, Qt.AlignCenter)
        layout.addSpacing(8)
        buttons = row(10)
        layout.addLayout(buttons)
        buttons.addStretch()
        for title, glyph, key, callback in [
            ('新建工程', 'new', 'Ctrl+N', window.new_project),
            ('打开工程', 'open', 'Ctrl+O', window.open_project),
            ('导入模型', 'import', 'Ctrl+I', window.import_cad),
        ]:
            button = make_button(title, callback)
            button.setIcon(icon(glyph, '#ffffff'))
            button.setIconSize(C.QSize(18, 18))
            button.setToolTip(shortcut_hint(f'{title}   {key}'))
            buttons.addWidget(button)
            window.idle_actions.append(button)
            setattr(self, glyph + '_button', button)
        buttons.addStretch()
        self.drop_note = label('', 12, '#a6bfd9')
        layout.addWidget(self.drop_note, 0, Qt.AlignCenter)
        layout.addStretch()
        self.set_draft(False)

    def set_draft(self, draft):
        self.title.setText('导入第一个模型' if draft else '开始光学设计')
        self.hint.setText('可先在属性编辑器设置光源、接收器和追迹参数。' if draft else
                          '从空白工程开始，或选用可直接仿真的平板和反射镜模板。')
        self.drop_note.setText('拖入 STEP、STP 或 NPZ 文件，保留已修改的参数。' if draft else
                               '也可拖入 .raylab、JSON 工程或 STEP、STP、NPZ 模型')
        self.new_button.setVisible(not draft)
        self.open_button.setVisible(not draft)
        primary = self.import_button if draft else self.new_button
        for button in (self.new_button, self.import_button):
            button.setObjectName('primary' if button is primary else '')
            button.style().polish(button)
