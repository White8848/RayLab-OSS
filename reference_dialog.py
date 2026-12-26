"""Read-only comparison of an engineering result and an absolute luminance CSV.

Coordinates are millimetres relative to the detector centre, ordered like
assembly_studio's matrix export. Only bilinear interpolation is performed.
"""
import csv
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np

from app_paths import DIALOG_DIR
from assembly import face_label
from camera_model import camera, measurement_name
from compare_maps import _indices, _reference, _stats
from compare_panel import _Maps, _DIFF, _LEVELS, _num
from ui_kit import (W, Qt, G, STYLE, INK, BLUE, GREY, GOLD, icon,
                    make_button, label, small_label, panel, note, divider)

CAUTION = ('请核对两次测量的光源驱动、接收面位置和观察条件。'
           '采用绝对亮度，不拟合增益，不自动旋转、平移或镜像。')


def _header(path, axes):
    """Check declared axes and physical quantity before accepting numeric samples."""
    with path.open('rb') as stream:
        line = stream.readline()
    try:
        text = line.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = line.decode('gb18030')
    row = next(csv.reader([text]), [])
    first = row[0] if row else ''
    compact = re.sub(r'[\s_^()]', '', unicodedata.normalize('NFKC', first).lower())
    if any(token in compact for token in ('lux', 'lx', '照度', 'w/', 'lm/', 'nit/s')):
        raise ValueError('参考量必须为亮度 (cd/m²)，不能用照度或功率密度代替')
    row, col = axes[1].lower(), axes[0].lower()
    allowed = ('', 'l', '亮度', 'luminance', f'{row}/{col}', f'{row}mm/{col}mm')
    name = re.sub(r'\[?(cd/m2|nits?)\]?$', '', compact)
    if name not in allowed:
        raise ValueError(f'左上角表头应为 {axes[1]}_mm / {axes[0]}_mm [cd/m²]。请检查行列方向及单位')
    if not name or name in ('l', '亮度', 'luminance') or 'mm' not in name or 'cd/m2' not in compact:
        return '表头未完全声明行列与单位，按当前接收面局部坐标 mm、亮度 cd/m² 读取。'
    return ''


@dataclass
class Comparison:
    summary: dict
    pixels: tuple
    tiles: tuple
    counts: np.ndarray


def compare_reference(cfg, result, reference, *, allow_partial=False):
    """Compare absolute fields on the existing ROI. The input arrays stay unchanged."""
    path = Path(reference).resolve()
    if 'luminance' not in result or 'roi_mask' not in result:
        raise ValueError('仿真结果须包含亮度矩阵和评价区掩码')
    prediction = np.asarray(result['luminance'])
    roi = np.asarray(result['roi_mask'])
    n, width = cfg['pixels'], float(cfg['width'])
    if not math.isfinite(width) or width <= 0 or n < 2 or prediction.shape != (n,n) or roi.shape != (n,n):
        raise ValueError('接收面尺寸、分辨率或评价区与结果不一致')
    if (prediction.dtype.kind not in 'fiu' or not np.isfinite(prediction).all()
            or (prediction < 0).any() or not np.isin(roi, [0,1]).all() or not roi.any()):
        raise ValueError('仿真亮度须为非负有限数，评价区须为非空的 0/1 掩码')
    roi = roi.astype(bool, copy=False)
    if cfg['axis'] not in ('+X','-X','+Y','-Y','+Z','-Z'):
        raise ValueError('接收面光轴无效')
    h, v = 'XYZ'.replace(cfg['axis'][-1], '')
    messages = [CAUTION]
    header_note = _header(path, h+v)
    if header_note:
        messages.append(header_note)
    x, y, raw = _reference(path)
    centers = ((np.arange(n) + .5)/n - .5)*width
    available = []
    for axis, letter in [(x,h), (y,v)]:
        delta = np.diff(axis)
        if not ((delta > 0).all() or (delta < 0).all()):
            raise ValueError(f'{letter} 坐标必须严格递增或递减，不能重复或乱序')
        available.append((centers >= axis.min() - 1.e-7) & (centers <= axis.max() + 1.e-7))
    overlap = roi & available[0][None,:] & available[1][:,None]
    count, full = int(overlap.sum()), int(roi.sum())
    if not count:
        raise ValueError('参考坐标与评价区没有重叠，请检查接收面中心和 mm 单位')
    if count < full:
        desc = f'参考图只覆盖评价区 {count/full:.2%}（{count:,}/{full:,} 个像素）'
        if not allow_partial:
            raise ValueError(desc + '。禁止外推。请提供完整数据或勾选“仅比较重叠区”')
        messages.append(desc + '，仅对重叠区计算，不能代表整面。')
    row, col = np.nonzero(overlap)
    # compare_maps uses a fixed 1 mm tile. Check interpolation gaps against
    # the actual detector tile below instead.
    i, j, u, xinfo = _indices(x, centers[col], h, [])
    k, l, t, yinfo = _indices(y, centers[row], v, [])
    ref = (1.-t)*((1.-u)*raw[k,i]+u*raw[k,j]) + t*((1.-u)*raw[l,i]+u*raw[l,j])
    pred = prediction[overlap].astype(float, copy=False)

    # Match assembly.roi_stats and compare_maps. The original rectangular grid
    # stays fixed when clipping a partially covered reference.
    pitch = result.get('metrics', {}).get('tile_mm')
    if pitch is None and cfg.get('roi_mode') == 'face':
        side = min(n, max(1, round(width)))
    elif pitch is None:
        radius = float(cfg['roi'])
        side = min(n, max(5, round(width/min(1., radius/6))))
    else:
        side = round(width/float(pitch))
    if not 1 <= side <= n:
        raise ValueError('评价面元尺寸与仿真网格不一致')
    for letter, info in ((h,xinfo), (v,yinfo)):
        interval = info['max_interpolation_interval_mm']
        if interval > width/side + 1.e-7:
            messages.append(f'{letter} 方向最大插值间距 {interval:.4g} mm 超过面元边长，局部起伏可能被低估。')
    loc = np.floor((np.arange(n)+.5)*side/n).astype(np.int32)
    code = loc[row]*side + loc[col]
    counts = np.bincount(code, minlength=side*side)
    keep = counts >= max(1., .55*(n/side)**2)
    if not keep.any():
        raise ValueError('未找到覆盖率达到 55% 的面元，请检查评价范围和采样间距')
    a,b = [np.bincount(code, weights=values, minlength=side*side)[keep]/counts[keep]
           for values in (ref,pred)]
    diff = b-a
    mean = float(a.mean())
    absolute = np.abs(diff)
    positive = a > 0
    errors = dict(bias_cd_m2=float(diff.mean()), mae_cd_m2=float(absolute.mean()),
                  rmse_cd_m2=float(np.sqrt(np.mean(diff**2))), max_abs_cd_m2=float(absolute.max()),
                  relative_mean_error_pct=100.*float(diff.mean())/mean if mean else None,
                  relative_mae_pct=100.*float(absolute.mean())/mean if mean else None,
                  mape_pct=100.*float((absolute[positive]/a[positive]).mean()) if positive.any() else None,
                  mape_excluded_zero_tiles=int((~positive).sum()))
    if not all(np.isfinite(x) for x in errors.values() if x is not None):
        raise ValueError('误差计算超出数值范围，请检查亮度单位')
    if not mean:
        messages.append('参考平均亮度为零，相关相对误差未定义。')
    if result.get('warning'):
        messages.append('仿真提示：' + str(result['warning']))
    sources = [{key: lamp[key] for key in ('source', 'enabled', 'mcd', 'source_mode',
                'ray_flux_lm', 'angle_csv', 'ray_csv', 'tilt', 'azimuth', 'rotation',
                'led_size', 'exponent') if key in lamp}
               for lamp in [cfg, *cfg.get('extra_sources', [])]]
    summary = dict(reference_csv=str(path), detector_width_mm=width, pixel_pitch_mm=width/n,
                   simulation_sources=sources,
                   axis=cfg['axis'], detector_center_mm=list(cfg['detector']),
                   coordinate_origin='接收面中心', coordinates={h:xinfo, v:yinfo},
                   roi_pixels=full, covered_pixels=count, roi_coverage=count/full,
                   tile_mm=width/side, min_tile_coverage=.55, retained_tiles=int(keep.sum()),
                   retained_pixels=int(counts[keep].sum()), reference=_stats(a), prediction=_stats(b),
                   reference_overlap_mean_cd_m2=float(ref.mean()), prediction_overlap_mean_cd_m2=float(pred.mean()),
                   errors=errors, camera=camera(cfg), cone_half_angle_deg=None if camera(cfg)['enabled'] else cfg['angle'],
                   method='以接收面中心为原点，在参考图内双线性插值到评价区像素中心，不外推。面元等权，差值为仿真减参考。',
                   notes=messages)
    if cfg.get('roi_mode') == 'face':
        summary.update(roi_mode='face', roi_face=deepcopy(cfg['roi_face']),
                       roi_reference_radius_mm=cfg['roi'])
    pixels, tiles = [], []
    for values, means in [(ref,a), (pred,b)]:
        p = np.full((n,n), np.nan)
        p[overlap] = values
        pixels.append(p)
        q = np.full(side*side, np.nan)
        q[keep] = means
        tiles.append(q.reshape(side,side))
    return Comparison(summary, tuple(pixels), tuple(tiles), counts.reshape(side,side))


def save_comparison(result, filename):
    """Export the summary (JSON) or the retained cells as a coordinate table (CSV)."""
    path = Path(filename)
    summary = result.summary
    if path.resolve() == Path(summary['reference_csv']).resolve():
        raise ValueError('请另选文件名，保留原始参考数据')
    if path.suffix.lower() == '.json':
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    elif path.suffix.lower() == '.csv':
        a,b = result.tiles
        n = len(a)
        pos = ((np.arange(n)+.5)/n-.5)*summary['detector_width_mm']
        h, v = summary['coordinates']
        with path.open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([h+'_mm', v+'_mm', 'reference_cd_m2','predicted_cd_m2',
                             'prediction_minus_reference_cd_m2','overlap_pixels'])
            for i,j in zip(*np.nonzero(np.isfinite(a))):
                writer.writerow([pos[j],pos[i],a[i,j],b[i,j],b[i,j]-a[i,j],result.counts[i,j]])
    else:
        raise ValueError('请选择 CSV 或 JSON 文件')
    return path


class _ReferenceMaps(_Maps):
    """Use the same colors, cursor, and calibrated scales as the A/B comparison page."""

    def show_data(self, cfg, fields):
        self.marker = None
        self.rectangles, self.images = [], []
        self.enhance = False
        self.cfgs = (cfg, cfg, cfg)
        self.fields = [fields[0], fields[1], fields[1]-fields[0]]
        self.peak = max(float(np.nanmax(field)) for field in fields)
        self.span = float(np.nanmax(np.abs(self.fields[2])))
        for i, field in enumerate(self.fields):
            valid = np.isfinite(field)
            scale = (self.span if i == 2 else self.peak) or 1.
            unit = field[valid]/scale
            idx = np.rint((1.+unit)*256 if i == 2 else unit*512).clip(0,512).astype(int)
            rgb = np.full((*field.shape,3), [228,234,241], dtype=np.uint8)
            rgb[valid] = (_DIFF if i==2 else _LEVELS)[idx]
            rgb = np.ascontiguousarray(rgb[::-1])
            h,w = field.shape
            self.images.append(G.QImage(rgb.data,w,h,3*w,G.QImage.Format_RGB888).copy())
        self.update()


def _percent(value):
    if value is None:
        return '—'
    return f'{value:.2g}%' if 0 < abs(value) < .01 else f'{value:.2f}%'


def _ratio(value):
    return '—' if value is None else f'{value:.2%}'


def _button(*args):
    item = make_button(*args)
    item.setAutoDefault(False)
    return item



class ReferenceDialog(W.QDialog):
    """Read-only comparison. Loading a CSV never edits or recalculates the project."""

    def __init__(self, cfg, result, parent=None):
        super().__init__(parent)
        self.cfg = deepcopy(cfg)
        self.result = {k: deepcopy(result[k]) for k in ('luminance', 'roi_mask', 'metrics', 'warning')
                       if k in result}
        self.source_path = self.comparison = None
        self.setWindowTitle('外部参考对标  ·  亮度')
        self.setWindowIcon(icon('plot'))
        self.setStyleSheet(STYLE)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setMinimumSize(880, 584)
        screen = self.screen().availableGeometry()
        self.resize(min(1140, screen.width()-60), min(764, screen.height()-90))
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        bar, line = panel('tools', (12,8,12,8), 9, True)
        layout.addWidget(bar)
        line.addWidget(_button('导入亮度 CSV…', self._choose, 'open', 'run'))
        line.addWidget(divider(True))
        self.partial = W.QCheckBox('仅比较重叠区')
        self.partial.setToolTip('仅当参考图缺少部分 ROI 时使用。不会推算图外亮度。')
        self.partial.toggled.connect(self._recalculate)
        line.addWidget(self.partial)
        self.tiled = W.QCheckBox('按面元显示')
        self.tiled.setChecked(True)
        self.tiled.setToolTip('取消后按原始仿真像素显示。下方统计始终以面元为单位。')
        self.tiled.toggled.connect(self._draw)
        line.addWidget(self.tiled)
        line.addStretch(1)
        self.exports = []
        for title, suffix in [('摘要 JSON','json'), ('面元 CSV','csv'), ('图片 PNG','png')]:
            button = _button(title, lambda checked=False, ext=suffix: self._export(ext), 'export', 'sub')
            line.addWidget(button)
            self.exports.append(button)
        h, v = 'XYZ'.replace(cfg['axis'][-1], '')
        info, sub = panel('subbar', (13,7,13,7), 4)
        layout.addWidget(info)
        sub.addWidget(note(f'CSV 左上角建议填 {v}_mm / {h}_mm [cd/m²]，首行填 {h}，首列填 {v}。'
                           '坐标单位 mm，原点为接收面中心，行列均可递增或递减。'))
        sub.addWidget(note(CAUTION))
        self.report_frame, report = panel()
        layout.addWidget(self.report_frame, 1)
        header, top = panel('header', (13,6,13,6), 5)
        report.addWidget(header)
        self.name = small_label('',13,INK)
        self.detail = small_label('',12,GREY)
        top.addWidget(self.name)
        top.addWidget(self.detail)
        self.maps = _ReferenceMaps()
        self.maps.setMinimumHeight(168)
        self.maps.probe.connect(self._readout)
        report.addWidget(self.maps, 1)
        status, row = panel('section', (13,5,13,5), 8, True)
        report.addWidget(status)
        self.probe = small_label('',12,INK)
        self.coverage = label('',12,BLUE,600)
        row.addWidget(self.probe,1)
        row.addWidget(self.coverage)
        grid = W.QGridLayout()
        grid.setContentsMargins(13,7,13,7)
        grid.setVerticalSpacing(5)
        grid.setHorizontalSpacing(15)
        report.addLayout(grid)
        captions = ['面元统计  (cd/m²)', '均值', 'P10', 'P90', '均匀度  P10/P90']
        errors = ['误差  B − A', '平均差', '绝对误差均值', '均方根误差', '平均差 / A 均值']
        self.values = []
        for j, text in enumerate(captions):
            align = Qt.AlignLeft if j == 0 else Qt.AlignRight
            grid.setColumnStretch(j,1)
            grid.addWidget(label(text,12),0,j,align)
            grid.addWidget(label(errors[j],12),4,j,align)
        for i, title in ((1,'A    外部参考'),(2,'B    当前仿真'),(5,'B − A')):
            grid.addWidget(label(title,13,INK,600),i,0)
            for j in range(1,5):
                value = label('—',14,BLUE if i == 5 else INK,600,'Segoe UI')
                grid.addWidget(value,i,j,Qt.AlignRight)
                self.values.append(value)
        grid.addWidget(divider(),3,0,1,5)
        footer, row = panel('subbar',(13,5,13,6),4)
        self.method = note('')
        self.alert = label('',12,GOLD)
        self.alert.setWordWrap(True)
        self.alert.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        row.addWidget(self.method)
        row.addWidget(self.alert)
        report.addWidget(footer)
        bottom, row = panel('foot',(13,6,12,6),8,True)
        layout.addWidget(bottom)
        self.status = small_label('',12,INK)
        row.addWidget(self.status,1)
        row.addWidget(_button('关闭', self.reject, None, 'sub'))
        self._clear()

    def _clear(self, error=''):
        self.comparison = None
        self.maps.fields, self.maps.rectangles, self.maps.images = [], [], []
        self.maps.marker = None
        self.maps.message = '未能导入，请检查下方提示' if error else '导入参考亮度矩阵，查看同一色标下的亮度与差值'
        self.maps.update()
        self.coverage.setText('ROI 覆盖率    —')
        self.name.setText('A    ' + (self.source_path.name if self.source_path else '等待导入'))
        self.name.setToolTip(str(self.source_path or ''))
        center = ', '.join(f'{p:g}' for p in self.cfg['detector'])
        self.detail.setText(f"B    当前仿真    |    {self.cfg['axis']}    中心 ({center}) mm"
                            f"    边长 {self.cfg['width']:g} mm    {self.cfg['pixels']} × {self.cfg['pixels']} px"
                            '    |    ' + measurement_name(self.cfg))
        cam = camera(self.cfg)
        if cam['enabled']:
            self.detail.setText(self.detail.text() + f"    偏移 ({cam['u']:g}, {cam['v']:g}) mm")
        if self.cfg.get('roi_mode') == 'face':
            self.detail.setText(self.detail.text() + '    |    ' + face_label(self.cfg))
        self.detail.setToolTip(self.detail.text())
        self.method.setText('参考图双线性插值到评价区像素中心，不外推。差值为仿真减参考。')
        self.alert.setText(error)
        self.alert.setVisible(bool(error))
        self.status.setText('导入失败' if error else '只读对标    |    原工程与仿真结果保持不变')
        self.probe.clear()
        for item in self.values:
            item.setText('—')
        for button in self.exports:
            button.setEnabled(False)

    def _choose(self):
        here = self.source_path.parent if self.source_path else DIALOG_DIR
        path, _ = W.QFileDialog.getOpenFileName(self, '导入绝对亮度矩阵', str(here), '亮度矩阵 (*.csv)')
        if path:
            self.load_reference(path)

    def load_reference(self, filename):
        self.source_path = Path(filename)
        return self._recalculate()

    def _recalculate(self):
        if not self.source_path:
            return False
        self._clear()
        try:
            self.comparison = compare_reference(self.cfg, self.result, self.source_path,
                                                allow_partial=self.partial.isChecked())
        except (ValueError, OSError, csv.Error, IndexError, OverflowError, ZeroDivisionError) as error:
            self._clear(str(error))
            return False
        data = self.comparison.summary
        parts = []
        for name, x in data['coordinates'].items():
            lo, hi = x['reference_range_mm']
            order = '↑' if x['order']=='ascending' else '↓'
            parts.append(f"{name}  [{lo:g}, {hi:g}] mm  ({x['count']}{order})")
        self.name.setText(f'A    {self.source_path.name}    |    ' + '      '.join(parts))
        self.name.setToolTip(str(self.source_path) + '\n' + self.name.text())
        self.coverage.setText(f"ROI 覆盖率    {data['roi_coverage']:.2%}    "
                              f"({data['covered_pixels']:,} / {data['roi_pixels']:,} px)")
        values = []
        for key in ('reference','prediction'):
            stat = data[key]
            values.extend(_num(stat[k]) for k in ('mean_cd_m2','p10_cd_m2','p90_cd_m2'))
            values.append(_ratio(stat['p10_over_p90']))
        errors = data['errors']
        values.extend(_num(errors[k]) for k in ('bias_cd_m2','mae_cd_m2','rmse_cd_m2'))
        values.append(_percent(errors['relative_mean_error_pct']))
        for item, val in zip(self.values, values):
            item.setText(val)
        self.method.setText(f"{data['retained_tiles']:,} 个有效面元，边长 {data['tile_mm']:.4g} mm。"
                            '参考图双线性插值，不外推。按覆盖率 ≥ 55% 的面元等权统计，未拟合亮度。')
        warnings = '  '.join(data['notes'][1:])
        self.alert.setText(warnings)
        self.alert.setVisible(bool(warnings))
        self.status.setText('只读对标    |    灰色表示评价区外、无覆盖或被筛除的面元。差图中红色表示仿真偏高，蓝色表示偏低。')
        for button in self.exports:
            button.setEnabled(True)
        self._draw()
        return True

    def _draw(self):
        if self.comparison is None:
            return
        fields = self.comparison.tiles if self.tiled.isChecked() else self.comparison.pixels
        self.maps.show_data(self.cfg, fields)
        self._readout('')

    def _readout(self, text):
        view = '面元' if self.tiled.isChecked() else '像素'
        self.probe.setText(text or f'{view}亮度    |    移动鼠标可查看同一坐标的参考值、仿真值与差值')

    def save_result(self, filename):
        if self.comparison is None:
            raise ValueError('请先导入参考亮度矩阵')
        path = Path(filename)
        if path.suffix.lower() != '.png':
            return save_comparison(self.comparison, path)
        if path.resolve() == self.source_path.resolve():
            raise ValueError('请另选文件名，保留原始参考数据')
        self.maps.marker = None
        self._readout('')
        if not self.report_frame.grab().save(str(path), 'PNG'):
            raise OSError('无法写入 PNG 文件')
        return path

    def _export(self, suffix):
        if self.comparison is None:
            return
        default = self.source_path.with_name(self.source_path.stem+'_对标.'+suffix)
        filename, _ = W.QFileDialog.getSaveFileName(self, '另存对标结果', str(default),
                                                    f'{suffix.upper()} (*.{suffix})')
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != '.' + suffix:
            path = path.with_name(path.name + '.' + suffix)
            if path.exists() and W.QMessageBox.question(
                    self, '确认替换', f'文件 {path.name} 已存在，是否替换？') != W.QMessageBox.Yes:
                return
        try:
            path = self.save_result(path)
        except (OSError, ValueError, TypeError) as error:
            W.QMessageBox.warning(self, '未能保存', str(error))
            return
        self.status.setText('已保存    ' + str(path))
