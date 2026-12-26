"""Saved LightTools illuminance receiver browser; never launches LightTools."""
from html import escape
import json
from pathlib import Path

import numpy as np

from compare_panel import _LEVELS, _DIFF, _font
from lt_reference import list_receivers, read_receiver, compare_receiver, export_csv
from ui_kit import (W, G, C, Qt, STYLE, INK, GREY, GOLD, BLUE, LINE, icon,
                    panel, label, make_button, choice, divider)


def _fmt(value, digits=2):
    if value is None:
        return '—'
    return f'{value:.3g}' if abs(value)>1.e6 else f'{value:,.{digits}f}'


class _Worker(C.QThread):
    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn = fn
        self.error = ''
        self.value = None

    def run(self):
        try:
            self.value = self.fn()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class _Views(W.QWidget):
    probe = C.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumHeight(229)
        self.fields = []
        self.boxes = []
        self.marker = None
        self.empty = '选择本机 .lts 工程，查看已保存的正向照度网格'

    def show_data(self, rec=None, comp=None):
        self.fields, self.boxes, self.marker = [], [], None
        if rec:
            ext = comp['bounds'] if comp else rec['bounds']
            self.extent = tuple(map(float, ext))
            self.unit = 'mm' if rec['coordinate_units'].lower().startswith('millimet') else rec['coordinate_units']
            if not rec['metric']:
                self.unit = 'UV'
            self.phot = 'lx' if rec['units'].lower() in ('lux','lx') else rec['units']
            self.mask = comp['mask'] if comp else np.ones(rec['shape'], bool)
            matrices = ([comp[k] for k in ('reference','simulation','error')] if comp else [rec['grid']])
            bound = max(float(m[self.mask].max()) for m in matrices[:2])
            for i, m in enumerate(matrices):
                diff = i == 2
                limit = float(np.abs(m[self.mask]).max()) if diff else bound
                scale = (256 if diff else 512) / (limit or 1.)
                index = np.rint(np.clip(m[::-1]*scale + (256 if diff else 0), 0, 512)).astype(np.int32)
                rgb = (_DIFF if diff else _LEVELS)[index]
                rgb[~self.mask[::-1]] = (241, 245, 249)
                ny, nx = m.shape
                image = G.QImage(rgb.data, nx, ny, nx*3, G.QImage.Format_RGB888).copy()
                self.fields.append((m, limit, image))
        self.update()

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor('white'))
        p.setPen(G.QColor(GREY))
        self.boxes = []
        if not self.fields:
            p.drawText(self.rect(), Qt.AlignCenter, self.empty)
            return
        x0, x1, y0, y1 = self.extent
        cell = self.width() // len(self.fields)
        ratio = (x1-x0)/(y1-y0)
        fw = max(1, int(min(cell-80, (self.height()-94)*ratio)))
        fh = max(1, int(min(self.height()-94, (cell-80)/ratio)))
        y = 26 + (self.height()-94-fh)//2
        for i, (m, bound, image) in enumerate(self.fields):
            x = i*cell + (cell-fw)//2 + 12
            box = C.QRect(x,y,fw,fh)
            self.boxes.append(box)
            p.setFont(_font(13, True))
            p.setPen(G.QColor(INK))
            caption = ('LightTools','RayLab','RayLab − LightTools')[i]
            p.drawText(C.QRect(i*cell,y-26,cell,22), Qt.AlignCenter, caption+'   ·   '+self.phot)
            p.drawImage(box, image)
            p.setPen(G.QPen(G.QColor('#b5c8dc')))
            p.drawRect(box.adjusted(-1,-1,0,0))
            p.setPen(G.QColor(GREY))
            p.setFont(_font(11,number=True))
            for j in range(3):
                xv, yv = x0 + j*(x1-x0)/2, y1 - j*(y1-y0)/2
                xv = 0 if abs(xv)<1.e-9 else xv
                yv = 0 if abs(yv)<1.e-9 else yv
                if fw>100 or j==1:
                    p.drawText(C.QRect(x+j*fw//2-35,y+fh+2,70,15), Qt.AlignCenter, f'{xv:.4g}')
                if fh>50 or j==1:
                    p.drawText(C.QRect(x-52,y+j*fh//2-8,48,16), Qt.AlignRight|Qt.AlignVCenter,f'{yv:.4g}')
            right = x+fw
            grad = G.QLinearGradient(x,0,right,0)
            colors = _DIFF if i==2 else _LEVELS
            for j in range(0,513,32):
                grad.setColorAt(j/512, G.QColor(*map(int, colors[j])))
            p.fillRect(C.QRect(x,y+fh+26,fw,8), G.QBrush(grad))
            vals = (-bound,0,bound) if i==2 else (0,bound/2,bound)
            for j, v in enumerate(vals):
                if fw>130 or j==1:
                    pos = (Qt.AlignLeft,Qt.AlignHCenter,Qt.AlignRight)[j]
                    p.drawText(C.QRect(x,y+fh+35,fw,19),pos|Qt.AlignVCenter,f'{v:.4g}')
            if self.marker:
                ix, iy = self.marker
                mz = m.shape
                xx = x+int((ix+.5)*fw/mz[1])
                yy = y+int((mz[0]-iy-.5)*fh/mz[0])
                for color, width in (('#13253b',3),('white',1)):
                    p.setPen(G.QPen(G.QColor(color),width))
                    p.drawLine(xx-6,yy,xx+6,yy)
                    p.drawLine(xx,yy-6,xx,yy+6)

    def mouseMoveEvent(self, event):
        pt = event.pos()
        for box in self.boxes:
            if box.contains(pt):
                ny, nx = self.mask.shape
                ix = min(nx-1, int((pt.x()-box.x()+.5)*nx/box.width()))
                iy = ny-1-min(ny-1, int((pt.y()-box.y()+.5)*ny/box.height()))
                self.marker = (ix,iy)
                x0,x1,y0,y1 = self.extent
                xx = x0+(ix+.5)*(x1-x0)/nx
                yy = y0+(iy+.5)*(y1-y0)/ny
                vals = [arr[iy,ix] for arr, _, _ in self.fields]
                row = f'X {xx:.4f}    Y {yy:.4f}  {self.unit}         '
                if self.mask[iy,ix]:
                    row += '       '.join(f'{name}  {v:,.2f}' for name,v in zip(('LightTools','RayLab','差值'),vals))+'  '+self.phot
                else:
                    row += '有效区域外'
                self.probe.emit(row)
                self.update()
                return
        self.leaveEvent(event)

    def leaveEvent(self, event):
        self.marker = None
        self.probe.emit('')
        self.update()


class LTDialog(W.QDialog):
    """Use values() on acceptance. The caller owns all changes to the project."""
    def __init__(self, project, result=None, parent=None):
        super().__init__(parent)
        self.cfg, self.result = project, result
        self._job = None
        self._closing = False
        self.path = ''
        self.receivers = []
        self.receiver = self.comparison = None
        self.setStyleSheet(STYLE)
        self.setWindowIcon(icon('compare'))
        self.setWindowTitle('LightTools 参考数据  ·  入射照度对比')
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint)
        self.resize(1190, 805)
        self.setMinimumSize(975, 675)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        head, line = panel('header',(16,9,15,9),10,True)
        layout.addWidget(head)
        line.addWidget(label('LightTools   /   参考对比',16,INK,600))
        self.source = label('未载入文件',12)
        self.source.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        line.addWidget(self.source,1)
        self.open_button = make_button('打开 .lts',self._choose,'open','sub')
        line.addWidget(self.open_button)
        self.reload_button = make_button('重新读取',lambda:self.load(self.path),'','sub')
        line.addWidget(self.reload_button)
        self.export_button = make_button('导出',None,'export','sub')
        menu = W.QMenu(self)
        for k, text in [('csv','当前网格 CSV'),('json','接收器通量及指标 JSON'),('png','热图 PNG')]:
            menu.addAction(text, lambda checked=False, fmt=k:self._save(fmt))
        self.export_button.setMenu(menu)
        line.addWidget(self.export_button)
        row, columns = panel('body',(15,11,15,9),14,True)
        layout.addWidget(row)
        self.table = W.QTableWidget(0,6)
        self.table.setHorizontalHeaderLabels(['接收器','网格 X × Y','LT 通量','LT 吸收','RayLab','通量差'])
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(20)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setFixedHeight(183)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(84)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet('QTableWidget{border:1px solid #ced9e5;alternate-background-color:#f5f8fb;selection-background-color:#dcecff;selection-color:#08498d;font-size:12px}QHeaderView::section{background:#edf3f9;border:none;border-bottom:1px solid #d4dce6;color:#314760;font-size:12px;padding:5px 1px}')
        self.table.currentCellChanged.connect(self._row_changed)
        columns.addWidget(self.table, 2)
        sep = divider(True,183)
        columns.addWidget(sep)
        meta, ml = panel('body',(0,2,0,2),5)
        columns.addWidget(meta,1)
        self.title = label('已保存的正向照度',14,INK,600)
        self.title.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        ml.addWidget(self.title)
        self.info = label('只读访问文件中的网格和通量。\n不调用 LightTools 或工程内的外部文件。',12)
        self.info.setWordWrap(True)
        self.info.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Expanding)
        ml.addWidget(self.info,1)
        ml.addWidget(label('对比网格',12,BLUE,600))
        self.mode = choice({'0.125':'0.125 mm   ·   面积加权','1':'1 mm   ·   有效面积 ≥ 55%','native':'LightTools 原始网格'},240)
        self.mode.setToolTip('均按局部 X、Y 坐标比较入射照度。1 mm 分区由 8 × 8 个 0.125 mm 网格汇总。')
        ml.addWidget(self.mode)
        bar, bl = panel('pagebar',(16,6,16,6),12,True)
        layout.addWidget(bar)
        self.stats = []
        for title in ('有效格数','相关系数 r','平均绝对误差 lx','相对 MAE','均方根误差 lx','LT 均值 lx','RayLab 均值 lx'):
            lay = W.QVBoxLayout()
            lay.setSpacing(1)
            lay.addWidget(label(title,11))
            val = label('—',15,INK,600,'Segoe UI')
            val.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
            lay.addWidget(val)
            self.stats.append(val)
            bl.addLayout(lay,1)
        self.plot = _Views()
        layout.addWidget(self.plot,1)
        self.help = label('',12,BLUE)
        self.help.setAlignment(Qt.AlignCenter)
        self.help.setMinimumHeight(21)
        self.help.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        layout.addWidget(self.help)
        self.plot.probe.connect(lambda t:self.help.setText(t or self._tip))
        self._tip = '接收器通量按文件记录显示，表面入射可能包含重复命中。'
        self.help.setText(self._tip)
        foot, fl = panel('foot',(14,9,14,9),8,True)
        layout.addWidget(foot)
        self.status = label('仅读取参考。保存后，工程保留文件路径和所选接收器。',12)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.status.setMinimumHeight(34)
        fl.addWidget(self.status,1)
        self.clear_button = make_button('解除引用',self._clear,kind='sub')
        self.apply_button = make_button('保存引用',self.accept,'save','run')
        for b in (self.clear_button, make_button('取消',self.reject,kind='sub'), self.apply_button):
            fl.addWidget(b)
        for b in self.findChildren(W.QPushButton):
            b.setAutoDefault(False)
        saved = project.get('lt_reference')
        self.saved = saved if isinstance(saved,dict) else {}
        current = self.mode.findData(self.saved.get('resolution'))
        self.mode.setCurrentIndex(max(current,0))
        self.mode.currentIndexChanged.connect(self._recompare)
        self._toggle(False)
        path = self.saved.get('path')
        if isinstance(path,str) and path:
            self.load(path, self.saved.get('receiver'))

    def _toggle(self, busy):
        self.open_button.setEnabled(not busy)
        self.reload_button.setEnabled(bool(self.path) and not busy)
        self.export_button.setEnabled(bool(self.receiver) and not busy)
        self.apply_button.setEnabled(bool(self.receiver) and not busy)
        self.clear_button.setEnabled(bool(self.saved) and not busy)
        self.mode.setEnabled(not busy and bool(self.receiver))
        self.table.setEnabled(not busy)

    def _run(self, fn, done, text):
        if self._job is not None:
            return
        self.status.setText(text)
        self._toggle(True)
        job = self._job = _Worker(fn,self)
        def finish():
            self._job = None
            self._toggle(False)
            job.deleteLater()
            if self._closing:
                super(LTDialog,self).reject()
            elif job.error:
                self.status.setText(job.error[:260])
                self.status.setToolTip(escape(job.error))
                self._toggle(False)
            else:
                done(job.value)
                if self._job is None:
                    self._toggle(False)
        job.finished.connect(finish)
        job.start()

    def reject(self):
        if self._job is not None:
            self._closing = True
            self.status.setText('本次文件操作完成后关闭。')
        else:
            super().reject()

    def _choose(self):
        path, _ = W.QFileDialog.getOpenFileName(self,'选择明文 LightTools 工程','','LightTools 工程 (*.lts)')
        if path:
            self.load(path)

    def _reset_plot(self):
        self.receiver = self.comparison = None
        self.plot.show_data()
        for stat in self.stats:
            stat.setText('—')
        self.help.setText(self._tip)

    def load(self, path, receiver=None):
        if self._job is not None:
            return
        self._reset_plot()
        self.path = str(Path(path).absolute())
        self.source.setText(Path(path).name)
        self.source.setToolTip(escape(self.path))
        self.receivers = []
        self._incident_name = None
        self.table.setRowCount(0)
        self.title.setText('只读参考数据')
        self.info.setText('读取正向照度接收器。')
        def ready(rows):
            self.receivers = rows
            self._fill()
            prefer = receiver or 'Receiver_31'
            match = next((i for i,r in enumerate(rows) if r['name']==prefer),None)
            if receiver and match is None:
                self.status.setText('保存的接收器已不存在，请在表格中重新选择。')
                return
            self.table.setCurrentCell(match or 0,0)
        self._run(lambda:list_receivers(self.path),ready,'正在读取接收器、坐标和通量…')

    def _fluxes(self):
        values = {str(k):float(v) for k,v in ((self.result or {}).get('receiver_flux') or {}).items()}
        if getattr(self,'_incident_name',None) and 'incident_flux' in self.result:
            values[self._incident_name] = float(self.result['incident_flux'])
        return values

    def _fill(self):
        values = self._fluxes()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.receivers))
        suffix = ' lm' if all(rec['flux_units'].lower() in ('lumen','lumens','lm')
                              for rec in self.receivers) else ''
        self.table.setHorizontalHeaderLabels(['接收器','网格 X × Y','LT 通量'+suffix,
                                              'LT 吸收'+suffix,'RayLab lm','通量差'])
        for i,r in enumerate(self.receivers):
            self.table.setRowHeight(i,24)
            units = r['flux_units']
            lm = units.lower() in ('lumen','lumens','lm')
            flux = values.get(r['name']) if lm and r['ray_info']=='Incident' else None
            delta = flux/r['flux']-1 if flux is not None and r['flux'] else None
            texts = [r['name'],f"{r['shape'][1]} × {r['shape'][0]}",_fmt(r['flux'],6),
                     _fmt(r['absorbed'],6),_fmt(flux,6),f'{delta:+.2%}' if delta is not None else '—']
            for col, text in enumerate(texts):
                item = W.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(escape(f"{r['name']}    {r['ray_info']}    {units}"))
                if col==5 and delta is not None:
                    item.setForeground(G.QColor(BLUE if abs(delta)<.05 else GOLD))
                self.table.setItem(i,col,item)
        self.table.blockSignals(False)

    def _row_changed(self, row, *args):
        if row<0 or row>=len(self.receivers) or self._job is not None:
            return
        rec = self.receivers[row]
        self._reset_plot()
        self.title.setText(rec['name']+'    ·    '+(rec['surface'] or '接收面'))
        self.title.setToolTip(escape(self.title.text()))
        pos = ', '.join(f'{v:.5f}'.rstrip('0').rstrip('.') for v in rec['position'])
        unit = rec['coordinate_units']
        unit = 'mm' if unit.lower().startswith('millimet') else unit
        noise = {True:'开',False:'关',None:'未记录'}[rec['noise_reduction']]
        self.info.setText(f"中心   ({pos})  {unit}\n{rec['ray_info']}  ·  {rec['units']}   /   {rec['flux_units']}   ·   降噪 {noise}\n"
                          f"样本   {rec['samples']:,}    ·    LightTools {rec['version']}")
        self.info.setToolTip('局部边界  '+str(rec['bounds'])+'\n方向矩阵  '+str(rec['orientation']))
        def ready(record):
            if any(record.get(k) != v for k,v in rec.items()):
                self.status.setText('工程数据已变化，请重新读取后选择接收器。')
                return
            self.receiver = record
            self._recompare()
        self._run(lambda:read_receiver(self.path,rec['name']),ready,'正在读取照度列…')

    def _recompare(self,*args):
        if not self.receiver or self._job is not None:
            return
        rec = self.receiver
        mode = self.mode.currentData()
        def compute():
            try:
                return compare_receiver(self.cfg,self.result,rec,mode),''
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                return None,str(exc)
        def ready(value):
            self.comparison, reason = value
            comp = self.comparison
            if comp:
                self._incident_name = rec['name']
            self._fill()
            self.plot.show_data(rec, comp)
            if comp:
                q = comp['metrics']
                rel = q['rmae']
                texts = [f"{q['count']:,}", _fmt(q['corr'],5), _fmt(q['mae']),
                         f'{rel:.2%}' if rel is not None else '—', _fmt(q['rmse']),
                         _fmt(q['reference_mean']),_fmt(q['simulation_mean'])]
                for stat, val in zip(self.stats,texts):
                    stat.setText(val)
                self._tip = '局部 X、Y 对应  '+',  '.join(comp['axes'])+'    ·    单位 mm    ·    灰色为评价区外    ·    移动指针同步读数'
                msg = '全图使用相同照度色阶，差值另用对称色阶。相对 MAE 以参考均值为分母。'
                if mode == '1':
                    msg = '分区 P10 / P90      LightTools  '+_fmt(q['reference_uniformity'],4)+'      RayLab  '+_fmt(q['simulation_uniformity'],4)
            else:
                for stat in self.stats:
                    stat.setText('—')
                self._tip = 'LightTools 原始网格   ·   '+('局部 X、Y    '+self.plot.unit if rec['metric'] else '曲面 U、V 参数')+'    ·    移动指针读数'
                msg = reason
            self.help.setText(self._tip)
            self.status.setText(msg)
            self.status.setToolTip(msg)
        self._run(compute,ready,'正在按物理面积对齐网格…')

    def _save(self, fmt):
        if not self.receiver or self._job is not None:
            return
        path,_ = W.QFileDialog.getSaveFileName(self,'导出参考数据','RayLab_LT.'+fmt,f'{fmt.upper()} (*.{fmt})')
        if not path:
            return
        dst = Path(path)
        if dst.suffix.lower() != '.'+fmt:
            self.status.setText('扩展名不匹配，导出已取消。')
            return
        rec, comp = self.receiver, self.comparison
        if fmt=='png':
            img = G.QImage(self.plot.size()*2, G.QImage.Format_RGB32)
            img.setDevicePixelRatio(2.)
            self.plot.render(img)
            self.status.setText('热图已保存。' if img.save(path,'PNG') else '无法保存热图。')
            return
        flux = self._fluxes()
        def save():
            if fmt=='json':
                output = dict(receivers=self.receivers, simulated_flux_lm=flux, selected=rec['name'],
                              resolution=comp['resolution'] if comp else None,
                              metrics=comp['metrics'] if comp else None)
                dst.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
            else:
                export_csv(dst,rec,comp)
        self._run(save,lambda _:self.status.setText('数据已保存。'),'正在导出数据…')

    def _clear(self):
        self.receiver = None
        self.accept()

    def values(self):
        if not self.receiver:
            return {}
        return dict(path=self.path,receiver=self.receiver['name'],resolution=self.mode.currentData())
