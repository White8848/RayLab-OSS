"""Single planar contour in local U,V millimetres. Example CSV or TXT:

U,V
-3,-2
3,-2
3,2
0,1
-3,2

Point lists close automatically. DXF curves are sampled at most 2.8125° apart.
"""
import csv
import math
from pathlib import Path
import re

import numpy as np


MAX_POINTS = 1024
_CIRCLE_STEPS = 128


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def normalize_contour(points):
    """Return a simple, CCW, float64 polygon with implicit closure, preserving concavity."""
    try:
        xy = np.asarray(points, dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('轮廓应为两列坐标 U、V。') from exc
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3:
        raise ValueError('轮廓至少需要三个不同的点，每点应有 U、V 两个坐标。')
    if not np.isfinite(xy).all():
        raise ValueError('轮廓坐标必须是有限数。')
    if len(xy) > MAX_POINTS + 1:
        raise ValueError(f'轮廓过密，请简化至 {MAX_POINTS} 点以内。')
    # Work in translated, scaled coordinates so geometric tolerances do not
    # depend on the distance of the drawing from the origin.
    with np.errstate(over='ignore'):
        scale = np.ptp(xy, axis=0).max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('轮廓退化或坐标范围过大。')
    eps = 1.e-10
    p = (xy - xy[0]) / scale
    keep = np.r_[True, np.max(np.abs(np.diff(p, axis=0)), axis=1) > eps]
    xy, p = xy[keep], p[keep]
    if np.max(np.abs(p[-1])) <= eps:
        xy, p = xy[:-1], p[:-1]
    if len(p) > MAX_POINTS:
        raise ValueError(f'轮廓过密，请简化至 {MAX_POINTS} 点以内。')

    while len(p) >= 3:
        before, after = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
        length = np.linalg.norm(after, axis=1)
        straight = np.abs(_cross(before, after)) <= eps * np.maximum(length, np.roll(length, 1))
        if not straight.any():
            break
        if np.any(straight & ((before * after).sum(axis=1) <= 0)):
            raise ValueError('轮廓存在回折、重叠边或退化线段。')
        xy, p = xy[~straight], p[~straight]
    if len(p) < 3:
        raise ValueError('轮廓退化，请至少提供三个不共线的点。')

    # Any intersection (including tangency) of two non-adjacent edges is invalid.
    q = np.roll(p, -1, axis=0)
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    for i in range(len(p) - 2):
        j = np.arange(i + 2, len(p) - (i == 0))
        j = j[np.all((lo[j] <= hi[i] + eps) & (hi[j] >= lo[i] - eps), axis=1)]
        if len(j):
            a, b = p[i], q[i]
            c, d = p[j], q[j]
            u, v = (b - a) / length[i], (d - c) / length[j, None]
            x, y = _cross(u, c - a), _cross(u, d - a)
            s, t = _cross(v, a - c), _cross(v, b - c)
            if np.any((np.minimum(x, y) <= eps) & (np.maximum(x, y) >= -eps)
                      & (np.minimum(s, t) <= eps) & (np.maximum(s, t) >= -eps)):
                raise ValueError('轮廓存在自交、相切或重叠，请提供单一简单闭合轮廓。')
    area2 = _cross(p, q).sum()
    if abs(area2) <= eps:
        raise ValueError('轮廓面积过小或退化。')
    return xy if area2 > 0 else np.concatenate([xy[:1], xy[:0:-1]])


def _read_points(text):
    rows = []
    header = True
    for line, raw in enumerate(text.splitlines(), 1):
        raw = raw.partition('#')[0].strip()
        if not raw:
            continue
        if header:
            header = False
            name = re.sub(r'["\s_\(\)\[\]]|mm', '', raw.lower())
            if name in ('u,v', 'u;v', 'uv', 'x,y', 'x;y', 'xy'):
                continue
        columns = next(csv.reader([raw])) if ',' in raw else re.split(r'\s*;\s*|\s+', raw)
        try:
            a, b = columns
            rows.append((float(a), float(b)))
        except ValueError as exc:
            raise ValueError(f'轮廓文件第 {line} 行应为两列数值 U、V（mm）。') from exc
    return rows


def _number(value):
    try:
        x = float(value)
    except ValueError as exc:
        raise ValueError('DXF 含无效数值。') from exc
    if not np.isfinite(x):
        raise ValueError('DXF 含无效数值。')
    return x


def _get(tags, code, default=None):
    values = [v for k, v in tags if k == code]
    if not values and default is not None:
        return default
    if len(values) != 1:
        raise ValueError(f'DXF 组码 {code} 缺失或重复。')
    return _number(values[0])


def _xy(tags, n=0):
    return np.array([_get(tags, 10 + n), _get(tags, 20 + n)])


def _arc(center, radius, start, sweep):
    if radius <= 0 or not 0 < abs(sweep) <= math.tau:
        raise ValueError('DXF 圆弧的半径或角度无效。')
    count = max(2, math.ceil(abs(sweep) / math.tau * _CIRCLE_STEPS))
    angle = np.linspace(start, start + sweep, count + 1)
    return center + radius * np.column_stack([np.cos(angle), np.sin(angle)])


def _polyline(vertices):
    # DXF bulge is tan(signed sweep / 4), attached to the arc's first point.
    out = []
    for i, (a, bulge) in enumerate(vertices):
        b = vertices[(i + 1) % len(vertices)][0]
        out.append(a)
        if abs(bulge) > 1.e-10:
            dx, dy = b - a
            center = (a + b) / 2 + np.array([-dy, dx]) * ((1 / bulge - bulge) / 4)
            start = math.atan2(*(a - center)[::-1])
            out.extend(_arc(center, np.linalg.norm(a - center), start, 4 * math.atan(bulge))[1:-1])
        if len(out) > MAX_POINTS + 1:
            raise ValueError('DXF 多段线离散点过多，请简化轮廓。')
    return out


def _join(paths):
    """Order and orient LINE / ARC entities, requiring one unbranched loop."""
    if not paths:
        raise ValueError('DXF 中没有轮廓。')
    ends = np.array([[path[0], path[-1]] for path in paths])
    tol = max(1.e-9, np.ptp(ends.reshape(-1, 2), axis=0).max() * 1.e-8)
    used = np.zeros(len(paths), dtype=bool)
    out = list(paths[0])
    used[0] = True
    for _ in range(len(paths) - 1):
        match = np.max(np.abs(ends - out[-1]), axis=2) <= tol
        match[used] = False
        hits = np.argwhere(match)
        if len(hits) != 1 or np.max(np.abs(out[-1] - out[0])) <= tol:
            raise ValueError('DXF 线段有断口、分叉或多个轮廓，请仅保留一条闭合轮廓。')
        i, reverse = hits[0]
        used[i] = True
        path = paths[i][::-1] if reverse else paths[i]
        out.extend(path[1:])
    if np.max(np.abs(out[-1] - out[0])) > tol:
        raise ValueError('DXF 线段未闭合，请连接首尾端点。')
    return out[:-1]


def _dxf_entities(text):
    lines = text.strip().splitlines()
    if len(lines) % 2:
        raise ValueError('DXF 组码和值必须成对出现。')
    try:
        tags = [(int(k), v.strip()) for k, v in zip(lines[::2], lines[1::2]) if k.strip() != '999']
    except ValueError as exc:
        raise ValueError('DXF 组码无效，请另存为 ASCII DXF。') from exc
    records = []
    inside = found = False
    units = 0
    for i, (code, value) in enumerate(tags):
        if code == 9 and value == '$INSUNITS':
            if i + 1 >= len(tags) or tags[i + 1][0] != 70 or not tags[i + 1][1].isdecimal():
                raise ValueError('DXF 单位定义不完整。')
            units = int(tags[i + 1][1])
        if code == 0:
            name = value.upper()
            if name == 'SECTION':
                if inside:
                    raise ValueError('DXF 实体段未结束。')
                inside = (i+1 < len(tags) and tags[i+1][0] == 2 and tags[i+1][1].upper() == 'ENTITIES')
                if inside and found:
                    raise ValueError('DXF 含多个实体段。')
                found |= inside
            elif name == 'ENDSEC':
                inside = False
            elif inside:
                records.append((name, []))
        elif inside and records:
            records[-1][1].append((code, value))
    if inside or not records:
        raise ValueError('DXF 缺少完整的 ENTITIES 实体段。')
    mm = {0: 1., 1: 25.4, 2: 304.8, 4: 1., 5: 10., 6: 1000., 9: .0254,
          10: 914.4, 12: 1.e-6, 13: .001, 14: 100.}
    if units not in mm:
        raise ValueError('无法转换 DXF 单位，请另存为毫米。')
    return records, mm[units]


def _read_dxf(text):
    records, factor = _dxf_entities(text)
    paths, loops, z = [], [], []
    entities = iter(records)
    for kind, tags in entities:
        if loops:
            raise ValueError('DXF 仅支持单一闭合轮廓，不支持多条轮廓或孔。')
        if (_get(tags, 210, 0.) or _get(tags, 220, 0.) or _get(tags, 230, 1.) != 1.
                or _get(tags, 39, 0.) or _get(tags, 67, 0.)):
            raise ValueError('DXF 请仅保留模型空间内平行于 XY 面的二维轮廓。')
        z.append(_get(tags, 38 if kind == 'LWPOLYLINE' else 30, 0.))
        if kind == 'LINE':
            z.append(_get(tags, 31, 0.))
            paths.append(np.array([_xy(tags), _xy(tags, 1)]))
        elif kind == 'CIRCLE':
            loops.append(_arc(_xy(tags), _get(tags, 40), 0., math.tau)[:-1])
        elif kind == 'ARC':
            start, end = _get(tags, 50), _get(tags, 51)
            paths.append(_arc(_xy(tags), _get(tags, 40), math.radians(start),
                              math.radians((end - start) % 360.)))
        elif kind in ('LWPOLYLINE', 'POLYLINE'):
            if _get(tags, 70, 0) not in (1, 129):
                raise ValueError('DXF 请使用已闭合的二维直线或圆弧多段线。')
            if kind == 'LWPOLYLINE':
                starts = [i for i, (k, _) in enumerate(tags) if k == 10]
                if _get(tags, 90) != len(starts):
                    raise ValueError('DXF 顶点数与标注不符。')
                vertices = [tags[a:b] for a, b in zip(starts, starts[1:] + [len(tags)])]
            else:
                vertices = []
                for name, fields in entities:
                    if name == 'SEQEND':
                        break
                    if name != 'VERTEX' or _get(fields, 70, 0) or _get(fields, 30, 0.):
                        raise ValueError('DXF 含不支持的多段线顶点。')
                    vertices.append(fields)
                else:
                    raise ValueError('DXF 多段线缺少 SEQEND。')
            if any(k in (40, 41, 43) and _number(v) != 0. for d in [tags, *vertices] for k, v in d):
                raise ValueError('DXF 请将多段线宽度设为零。')
            loops.append(_polyline([(_xy(v), _get(v, 42, 0.)) for v in vertices]))
        else:
            raise ValueError(f'DXF 含不支持的实体 {kind}，请仅保留一条二维闭合轮廓。')
    if loops and paths:
        raise ValueError('DXF 仅支持单一闭合轮廓，不支持多条轮廓或孔。')
    if np.ptp(z) * factor > 1.e-7:
        raise ValueError('DXF 各段不在同一平面。')
    if sum(len(p) - 1 for p in paths) > MAX_POINTS:
        raise ValueError(f'DXF 离散点多于 {MAX_POINTS}，请简化轮廓。')
    return np.asarray(loops[0] if loops else _join(paths)) * factor


def read_contour(path):
    """Read CSV/TXT in mm, or ASCII DXF. Missing or unitless INSUNITS means mm."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in ('.csv', '.txt', '.dxf'):
        raise ValueError('仅支持 CSV、TXT 或 ASCII DXF 轮廓。')
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError('轮廓文件过大，请导出单独的轮廓（不超过 8 MB）。')
    try:
        text = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('请使用 UTF-8 文本或 ASCII DXF 文件。') from exc
    return normalize_contour(_read_dxf(text) if ext == '.dxf' else _read_points(text))


def write_contour(path, points):
    """Write a UTF-8 CSV without duplicating the first vertex."""
    path = Path(path)
    vertices = normalize_contour(points)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('U', 'V'))
        writer.writerows(vertices.tolist())
    return path
