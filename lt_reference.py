"""Read-only importer for saved LightTools forward illuminance data.

This module treats the input as bounded byte strings. It does not interpret
LightTools commands, follow external references, run macros or load objects.
All returned images use [local Y, local X], with Y increasing up.
"""
import csv
import math
import mmap
from pathlib import Path
import re

import numpy as np

_MAX_SIZE = 4 * 1024**3
_MAX_CELLS = 4_194_304
_MAX_AXIS = 8192
_LIMIT = 65536
_START = b'$ORASurfaceReceiverObj create'
_ARRAY = b'setRestoringSelectorName: "setMesh:";'
_END_ARRAY = b'} restoreThroughCreatorObj'
_NUMBER = re.compile(rb'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
_METRIC = {'millimeters', 'millimetres', 'mm'}
_RESOLUTIONS = ('0.125', 'native', '1')


def _text(data, key, default=''):
    match = re.search(rb'(?m)^[ \t]*' + key + rb':\s*"([^"\x00-\x1f]{0,256})"\s*;', data)
    if not match:
        return default
    return match[1].decode('utf-8', errors='replace').strip()


def _number(data, key, default=None):
    match = re.search(rb'(?m)^[ \t]*' + key + rb':\s*([^;\r\n]{1,64});', data)
    if not match:
        if default is not None:
            return default
        raise ValueError('缺少有效的 ' + key.decode())
    raw = match[1].strip()
    if not _NUMBER.fullmatch(raw):
        raise ValueError('数值无效 ' + key.decode())
    n = float(raw)
    if not math.isfinite(n) or abs(n) > 1.e100:
        raise ValueError('超出数值范围 ' + key.decode())
    return n


def _vector(data, key, n):
    match = re.search(rb'(?m)^[ \t]*' + key + rb':\s*(?:\[[0-9, ]{1,16}\]\s*)?\{([^}]{1,768})\}\s*;', data)
    cells = match[1].split() if match else []
    if len(cells) != n or not all(_NUMBER.fullmatch(v) and abs(float(v)) < 1.e12 for v in cells):
        raise ValueError('缺少有效的 ' + key.decode())
    return list(map(float, cells))


def _shape(nx, ny):
    if not (0 < nx <= _MAX_AXIS and 0 < ny <= _MAX_AXIS and nx * ny <= _MAX_CELLS
            and nx == int(nx) and ny == int(ny)):
        raise ValueError('网格尺寸无效或超过限制（单边 8192，合计 4194304 个网格）')
    return int(ny), int(nx)


def _decode(data, shape, start, end, inline):
    ny, nx = shape
    if end - start > 128 * nx * ny + 128 * nx + 4096:
        raise ValueError('照度网格记录过长')
    # Check the exact token grammar before accepting values. fromstring alone
    # accepts truncated input on older NumPy versions.
    def values(raw, n):
        tokens = raw.split()
        if len(tokens) != n or any(len(t) > 64 or not _NUMBER.fullmatch(t) for t in tokens):
            raise ValueError('照度列含非数字或长度与已声明的网格不符')
        return np.fromstring(raw, dtype=np.float64, sep=' ')
    if inline:
        # Short LightTools array literal. Large arrays use explicit columns.
        if nx * ny > 65536:
            raise ValueError('内联数组过大')
        out = values(data[start:end], nx * ny).reshape(nx, ny).T.copy()
    else:
        out = np.empty((nx, ny))
        column = re.compile(rb'\s*setArrCol:\s*\{([^{}]*)\}\s*;')
        for i in range(nx):
            match = column.match(data, start, min(end, start + 128 * ny + 512))
            if not match:
                raise ValueError(f'照度网格第 {i+1} 列缺失或损坏')
            out[i] = values(match[1], ny)
            start = match.end()
        if end - start > 512 or data[start:end].strip():
            raise ValueError('照度网格包含多余列或未知指令')
        out = out.T.copy()
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1.e100:
        raise ValueError('照度必须是有限的非负数')
    return out


def _metadata(data, a, b, units, version, surface_map):
    # All object/array searches are restricted to this one receiver.
    header = data[a:min(a + _LIMIT, b)]
    name = _text(header, b'setName')
    if not name or not name.isprintable():
        raise ValueError('接收器名称缺失')
    k = header.find(b'$ORAIlluminanceDataMeshObj create')
    if k < 0:
        return None
    head, mesh = header[:k], header[k:]
    if b'$ForwardSimFunction create' not in head:
        return None
    pos = _vector(head, b'setPosition', 3)
    ori = np.array(_vector(head, b'setOrientation', 9)).reshape(3, 3)
    bounds = _vector(mesh, b'setDataBounds', 6)[:4]
    if min(bounds[1]-bounds[0], bounds[3]-bounds[2]) < 1.e-10:
        raise ValueError(name + ' 的局部坐标范围无效')
    inline = re.search(rb'(?m)^[ \t]*setMesh:\s*\[([0-9]{1,8}),\s*([0-9]{1,8})\]\s*\{', mesh)
    selector = mesh.find(_ARRAY)
    if inline and (selector < 0 or inline.start() < selector):
        shape = _shape(int(inline[1]), int(inline[2]))
        start = a + k + inline.end()
        end = data.find(b'}', start, min(b, start + 8388608))
        literal = True
    elif selector >= 0:
        shape = _shape(_number(mesh, b'setXDim'), _number(mesh, b'setYDim'))
        start = a + k + selector + len(_ARRAY)
        end = data.find(_END_ARRAY, start, min(b, start + 128 * shape[1] * (shape[0]+1) + 4096))
        literal = False
    else:
        raise ValueError(name + ' 未找到支持的正向照度矩阵')
    if end < 0:
        raise ValueError(name + ' 保存网格不完整')
    trailer = data[end:min(b, end + 8192)]
    # Do not accidentally use totals from an intensity/luminance object.
    trailer = trailer.split(b'$ORABig2DArrayObj create', 1)[0].split(b'} restoreDataSet:', 1)[0]
    flux = _number(trailer, b'setTotalPower')
    absorbed = _number(trailer, b'setAbsorbedPower') if b'setAbsorbedPower:' in trailer else None
    if flux < 0 or (absorbed is not None and absorbed < 0):
        raise ValueError(name + ' 的通量或吸收量无效')
    noise = _text(trailer, b'setDoNoiseReduction')
    zone = re.search(rb'setSurfaceByPropertyZone:\s*\$ORAPropertyZoneObj_([0-9]{1,10});', data[max(a, b-_LIMIT):b])
    surface = surface_map.get(zone[1], '') if zone else ''
    metric = not surface or surface.lower().startswith(('planar', 'plane'))
    if np.allclose(bounds, [0., 1., 0., 1.], atol=1.e-9) and not surface:
        metric = False
    rec = dict(name=name, position=pos, orientation=ori.tolist(), shape=shape,
               bounds=bounds, units=_text(head, b'setIlluminanceUnits'),
               coordinate_units=units, flux_units=_text(trailer, b'setFluxUnits'),
               flux=flux, absorbed=absorbed,
               noise_reduction={'Yes': True, 'No': False}.get(noise),
               noise_kernel=_number(trailer, b'setBilateralKernelSizeN', 0),
               samples=int(_number(trailer, b'restoreNumSamples', 0)),
               ray_info=_text(head, b'setRayInfoToUse'), version=version,
               surface=surface, metric=metric, responsivity=_text(head, b'setResponsivity'))
    return rec, (start, end, literal)


def _read(path, name):
    path = Path(path)
    if path.suffix.lower() != '.lts' or str(path).startswith(('\\\\', '//')) or not path.is_file():
        raise ValueError('请选择本机可读的 LightTools .lts 文件')
    result, seen = [], set()
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        if not 32 <= size <= _MAX_SIZE:
            raise ValueError('工程文件过短或超过 4 GiB')
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            head = data[:_LIMIT]
            version = re.search(rb'(?m)^#LightTools\s+([0-9.]{1,24})', head)
            if not head.lstrip(b'\xef\xbb\xbf').startswith(b'#ORACAD Database File') or not version:
                raise ValueError('仅支持明文 ORACAD 格式的 LightTools 工程')
            units = _text(head, b'setUnits')
            a = data.find(_START)
            # Index referenced surfaces in one pass, never rescan a multi-GB
            # prefix per receiver, even for unknown or malicious zone IDs.
            surface_map = {}
            zones = re.compile(rb'\$ORAPropertyZoneObj create -> \$ORAPropertyZoneObj_([0-9]{1,10})\b')
            for index, zone in enumerate(zones.finditer(data, 0, max(0,a))):
                if index >= 200000:
                    raise ValueError('工程曲面属性记录过多')
                p = zone.start()
                info = data[max(0, p-1024):p].rsplit(b'$ORASurfaceInfoObj create', 1)[-1]
                surface_map[zone[1]] = _text(info, b'setSurfaceName')
            count = 0
            while a >= 0:
                count += 1
                if count > 256:
                    raise ValueError('接收器数量超过安全限制')
                nxt = data.find(_START, a+len(_START))
                b = size if nxt < 0 else nxt
                meta = _metadata(data, a, b, units, version[1].decode(), surface_map)
                if meta:
                    record, location = meta
                    if record['name'] in seen:
                        raise ValueError('存在同名接收器，请先在源工程中区分名称')
                    seen.add(record['name'])
                    result.append((record, location))
                a = nxt
            if name is not None:
                for record, location in result:
                    if record['name'] == name:
                        record['grid'] = _decode(data, record['shape'], *location)
                        return record
                raise ValueError(f'找不到可读取正向照度的接收器 {name}')
    if not result:
        raise ValueError('没有保存正向照度网格的表面接收器')
    return [rec for rec, _ in result]


def list_receivers(path):
    """Return saved forward illuminance metadata without allocating any grids."""
    return _read(path, None)


def read_receiver(path, name='Receiver_31'):
    """Read the selected saved illuminance grid and its metadata."""
    if not isinstance(name, str) or not name:
        raise ValueError('请指定接收器名称')
    return _read(path, name)


def _axis_grid(z, old, new):
    """Piecewise-constant area remapping along columns via prefix integrals."""
    scale = (old[1] - old[0]) / z.shape[1]
    q = np.clip((new-old[0]) / scale, 0, z.shape[1])
    index = q.astype(np.intp)
    fraction = q-index
    samples = index.clip(max=z.shape[1]-1)
    out = np.empty((len(z), len(new)-1))
    for k in range(0, len(z), 64):
        piece = z[k:k+64]
        summed = np.zeros((len(piece), piece.shape[1]+1))
        np.cumsum(piece, axis=1, out=summed[:, 1:])
        integral = summed[:, index] + fraction * piece[:, samples]
        out[k:k+64] = np.diff(integral, axis=1) * (scale / np.diff(new))
    return out


def _regrid(z, bounds, xedges, yedges):
    a = _axis_grid(z, bounds[:2], xedges)
    return _axis_grid(a.T, bounds[2:], yedges).T.copy()


def _oriented(cfg, result, receiver):
    if not receiver.get('metric', True):
        raise ValueError('此面使用曲面参数坐标，无法与平面逐格比较')
    if (receiver.get('units', '').lower() not in ('lux', 'lx')
            or receiver.get('coordinate_units', '').lower() not in _METRIC
            or receiver.get('flux_units', '').lower() not in ('lumen', 'lumens', 'lm')):
        raise ValueError('比较需要毫米、勒克斯及流明单位')
    if receiver.get('ray_info') != 'Incident' or receiver.get('responsivity') != 'Photometric':
        raise ValueError('仅支持光度模式下的入射照度')
    if result is None or 'incident_grid' not in result or 'roi_mask' not in result:
        raise ValueError('先运行含入射面照度和评价区的仿真，可单独查看或保存参考')
    if result.get('incident_surfaces') and result['incident_surfaces'][0] is not None:
        raise ValueError('主入射面为三维表面。请将主屏投影平面设为主面并重新仿真后对标。')
    img = np.asarray(result['incident_grid'], float)
    roi = np.asarray(result['roi_mask'])
    n = cfg.get('pixels')
    if (img.ndim != 2 or img.shape != (n, n) or roi.shape != img.shape
            or img.size > _MAX_CELLS or not img.size or not np.isfinite(img).all()
            or img.min() < 0 or img.max() > 1.e100 or not np.isin(roi, (0, 1)).all()):
        raise ValueError('当前仿真结果的照度或评价区与工程不符')
    axis = cfg.get('axis')
    if axis not in ('+X', '-X', '+Y', '-Y', '+Z', '-Z'):
        raise ValueError('无效的接收轴')
    normal = 'XYZ'.index(axis[1])
    basis = np.asarray(receiver['orientation'], float)
    expected = np.eye(3)[normal] * (1 if axis[0] == '+' else -1)
    if (basis.shape != (3,3) or not np.allclose(basis[:, 2], expected, atol=1.e-6, rtol=0)
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-6, rtol=0)
            or not np.allclose(basis, np.rint(basis), atol=1.e-6, rtol=0)
            or np.linalg.det(basis) < .999999):
        raise ValueError('接收面朝向不一致或含任意角度旋转，已停用逐格比较')
    center = np.array(cfg['detector'], dtype=float, copy=True)
    if center.shape != (3,):
        raise ValueError('接收器中心格式无效')
    face = cfg.get('incident_face')
    if face:
        try:
            pi, fi = face['part'], face['id']
            if min(pi, fi) < 0:
                raise ValueError
            part = result['parts'][pi]
            depth = np.asarray(part['mesh'])[np.asarray(part['face_ids']) == fi, :, normal]
            if not depth.size or not np.isfinite(depth).all() or np.ptp(depth) > 1.e-5:
                raise ValueError
            center[normal] = float(depth.flat[0])
        except (IndexError, KeyError, TypeError, ValueError):
            raise ValueError('无法从本次结果核实入射面的三维位置或平面度') from None
    if not np.allclose(center, receiver['position'], atol=1.e-4, rtol=0):
        raise ValueError('接收面位置不同，当前面中心为 (' + ', '.join(f'{v:.5g}' for v in center) + ') mm')
    ij = np.argmax(abs(basis[:, :2]), axis=0)
    if ij[0] > ij[1]:
        img, roi = img.T, roi.T
    step_x = 1 if basis[ij[0], 0] > 0 else -1
    step_y = 1 if basis[ij[1], 1] > 0 else -1
    labels = [('+' if step > 0 else '-') + 'XYZ'[idx] for idx, step in zip(ij, (step_x, step_y))]
    return img[::step_y, ::step_x], roi[::step_y, ::step_x].astype(bool), labels


def _statistics(a, b):
    err = b-a
    mae = float(np.mean(abs(err)))
    x, y = float(np.mean(a)), float(np.mean(b))
    corr = float(np.corrcoef(a, b)[0,1]) if len(a)>1 and np.ptp(a)>1e-12 and np.ptp(b)>1e-12 else None
    def uniformity(t):
        lo, hi = np.percentile(t, [10., 90.])
        return float(lo/hi) if hi > 0 else None
    return dict(count=len(a), reference_mean=x, simulation_mean=y, bias=y-x, mae=mae,
                rmse=float(np.sqrt(np.mean(err**2))), rmae=mae/x if x>0 else None,
                corr=corr, reference_uniformity=uniformity(a), simulation_uniformity=uniformity(b))


def compare_receiver(cfg, result, receiver, resolution='0.125'):
    """Compare absolute incident illuminance in the receiver's own XY coordinates."""
    if resolution not in _RESOLUTIONS:
        raise ValueError('请选择 0.125 mm、1 mm 或原始网格')
    img, roi, axes = _oriented(cfg, result, receiver)
    z = np.asarray(receiver['grid'], float)
    w = float(cfg['width'])
    bounds = np.array(receiver['bounds'], float)
    if (not 0 < w < 1e9 or z.ndim != 2 or z.size > _MAX_CELLS or not z.size
            or not np.isfinite(z).all() or z.min() < 0 or z.max() > 1.e100
            or bounds.shape != (4,) or not np.isfinite(bounds).all()
            or np.any(bounds[1::2] <= bounds[::2])):
        raise ValueError('照度网格或坐标范围无效')
    ext = (-w/2, w/2, -w/2, w/2)
    if resolution == 'native':
        x = np.linspace(*bounds[:2], z.shape[1]+1)
        y = np.linspace(*bounds[2:], z.shape[0]+1)
        ref = z.copy()
        model = _regrid(img, ext, x, y)
        mask = _regrid(roi, ext, x, y) >= .5
        mask &= ((x[:-1] >= -w/2-1.e-5) & (x[1:] <= w/2+1.e-5))[None, :]
        mask &= ((y[:-1] >= -w/2-1.e-5) & (y[1:] <= w/2+1.e-5))[:, None]
    else:
        # Snap the ±2 nm LightTools construction padding to exact bin edges.
        steps = max(1, math.ceil(w*8 - 1.e-10))
        if resolution == '1':
            steps = max(8, math.ceil(steps/8)*8)
        if steps**2 > _MAX_CELLS:
            raise ValueError('0.125 mm 对齐网格过大，请改用原始网格')
        x = y = (np.arange(steps+1) - steps/2) * .125
        snap = np.round((bounds-x[0])*8)/8 + x[0]
        padded = np.where(abs(bounds-snap) <= 5e-6, snap, bounds)
        if np.all(padded[1::2] > padded[::2]):
            bounds = padded
        ref = _regrid(z, bounds, x, y)
        model = _regrid(img, ext, x, y)
        mask = _regrid(roi, ext, x, y) >= .5
        mask &= ((x[:-1] >= bounds[0]-1.e-9) & (x[1:] <= bounds[1]+1.e-9))[None,:]
        mask &= ((y[:-1] >= bounds[2]-1.e-9) & (y[1:] <= bounds[3]+1.e-9))[:,None]
        if resolution == '1':
            def reduce(a):
                return a.reshape(steps//8, 8, steps//8, 8).sum(axis=(1,3))
            count = reduce(mask)
            ref = reduce(np.where(mask, ref, 0)) / np.maximum(count, 1)
            model = reduce(np.where(mask, model, 0)) / np.maximum(count, 1)
            mask = count >= 64*.55
            x = y = x[::8]
    if not mask.any():
        raise ValueError('没有足够的共同有效区域，请核实面位置、尺寸或改用原始网格')
    return dict(reference=ref, simulation=model, error=model-ref, mask=mask,
                x=(x[:-1]+x[1:])/2, y=(y[:-1]+y[1:])/2,
                bounds=(x[0], x[-1], y[0], y[-1]), axes=axes, receiver=receiver['name'],
                resolution=resolution, metrics=_statistics(ref[mask], model[mask]))


def export_csv(path, receiver, comparison=None):
    """Save either the original local grid or an aligned paired table."""
    path = Path(path)
    if path.suffix.lower() != '.csv':
        raise ValueError('请使用 .csv 扩展名，不能覆盖原工程')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        if comparison is None:
            z = receiver['grid']
            left, right, bottom, top = receiver['bounds']
            x = left + (np.arange(z.shape[1])+.5)*(right-left)/z.shape[1]
            y = bottom + (np.arange(z.shape[0])+.5)*(top-bottom)/z.shape[0]
            unit = receiver['coordinate_units'] if receiver['metric'] else 'UV'
            writer.writerow([f"Y / X ({unit})  {receiver['units']}", *x])
            writer.writerows([c, *row] for c, row in zip(y, z))
        else:
            writer.writerow(['LT_X_mm','LT_Y_mm','LightTools_lx','RayLab_lx','RayLab_minus_LT_lx','ROI'])
            x, y = comparison['x'], comparison['y']
            for i, v in enumerate(y):
                writer.writerows(zip(x, [v]*len(x), comparison['reference'][i],
                                     comparison['simulation'][i], comparison['error'][i],
                                     comparison['mask'][i].astype(int)))
