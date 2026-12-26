"""Selections are local to a part. A later matching rule overrides earlier rules."""
import csv
import math
from pathlib import Path
import zlib

import numpy as np


def number(value, low, high, label):
    if isinstance(value, (bool, str)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f'{label}须为数值')
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{label}须在 {low:g} 至 {high:g} 之间')
    return value


def validate_curve(curve):
    """Relative reflected intensity per steradian, not BRDF or ring-integrated energy."""
    if not isinstance(curve, (list, tuple, np.ndarray)) or (isinstance(curve, np.ndarray) and not curve.ndim):
        raise ValueError('散射曲线应为角度与相对光强的二维列表')
    if len(curve) == 0:
        return []
    if not 2 <= len(curve) <= 4096:
        raise ValueError('散射曲线需要 2 至 4096 行样本')
    points = []
    for i, point in enumerate(curve, 1):
        if (not isinstance(point, (list, tuple, np.ndarray)) or
                (isinstance(point, np.ndarray) and point.ndim != 1) or len(point) != 2):
            raise ValueError(f'散射曲线第 {i} 行需要且仅需要角度和相对光强两列')
        angle = number(point[0], 0., 90., '极角')
        value = number(point[1], 0., np.finfo(float).max, '相对光强')
        if points and angle <= points[-1][0]:
            raise ValueError(f'第 {i} 行极角必须大于上一行，不能重复或乱序')
        points.append([angle, value])
    if not any(v > 0 for _, v in points):
        raise ValueError('相对光强不能全部为零')
    return points


def read_curve(path):
    """Read UTF-8 comma-, tab- or semicolon-delimited files; skip one optional header."""
    pairs = []
    header = False
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            delimiter = '\t' if '\t' in line else ';' if ';' in line else ','
            values = next(csv.reader([line], delimiter=delimiter))
            if len(values) != 2:
                raise ValueError(f'CSV 第 {line_no} 行需要极角和相对光强两列')
            try:
                pairs.append([float(v.strip()) for v in values])
            except ValueError:
                if not pairs and not header and any(s in line.lower() for s in ('theta','angle','deg','角','°')):
                    header = True
                    continue
                raise ValueError(f'CSV 第 {line_no} 行必须是数字') from None
            if len(pairs) > 4096:
                raise ValueError('散射曲线最多 4096 行样本')
    if not pairs:
        raise ValueError('未找到散射数据')
    return validate_curve(pairs)


def mesh_tag(part):
    """Detect changed tessellation before reusing seed or local face indices."""
    data = np.ascontiguousarray(part['mesh'], dtype='<f4')
    checksum = zlib.crc32(data)
    if part.get('face_ids') is not None:
        checksum = zlib.crc32(np.ascontiguousarray(part['face_ids'], dtype='<i4'), checksum)
    return f'{len(data)}-{checksum:08x}'


def _ordinal(value, n, caption):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and 0 <= value < n:
        return int(value)
    raise ValueError(f'{caption}超出当前实体范围')


def _group(mesh, seed, flat, angle):
    """Flood only across shared edges, not corners or disjoint, parallel surfaces."""
    # Common STEP and NPZ inputs share float32 vertices. Compare exact stored
    # positions to avoid welding two nearby components across narrow air gaps.
    mesh = np.ascontiguousarray(mesh, dtype=np.float32)
    t = mesh.astype(np.float64)
    normals = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 0
    if not valid[seed]:
        raise ValueError('选择的三角片退化，无法建立法线')
    normals[valid] /= norms[valid, None]
    if flat:
        # Constrain both normal and offset relative to the seed plane.
        dot = normals @ normals[seed]
        plane = t[seed, 0] @ normals[seed]
        tol = max(1e-5, np.max(np.abs(t))*3e-7)
        valid &= (dot >= math.cos(math.radians(.025))) & (np.abs(t @ normals[seed] - plane) <= tol).all(axis=1)
    indices = np.flatnonzero(valid).astype(np.int32)
    if len(indices) == 1:
        return indices
    local_seed = int(np.searchsorted(indices, seed))
    coords = np.ascontiguousarray(mesh[indices])
    coords[coords == 0] = 0
    verts, inverse = np.unique(coords.view('V12').ravel(), return_inverse=True)
    ids = inverse.reshape(-1, 3)
    nxt = ids[:, [1, 2, 0]]
    codes = (np.minimum(ids, nxt)*np.int64(len(verts)) + np.maximum(ids, nxt)).ravel()
    order = np.argsort(codes)
    matches = np.flatnonzero(codes[order[:-1]] == codes[order[1:]])
    left, right = order[matches], order[matches+1]
    if not flat:
        face = normals[indices]
        cos = np.einsum('ij,ij->i', face[left//3], face[right//3])
        keep = cos >= math.cos(math.radians(angle))-1e-12
        left, right = left[keep], right[keep]
    # Closed manifold meshes have at most one neighbour across each edge.
    adjacency = np.full(len(codes), -1, np.int32)
    adjacency[left], adjacency[right] = right//3, left//3
    adjacency = adjacency.reshape(-1, 3)
    # Extra sentinel entry makes an unpaired boundary edge unreachable.
    seen = np.zeros(len(indices)+1, np.bool_)
    seen[local_seed] = seen[-1] = True
    frontier = np.array([local_seed], np.int32)
    while len(frontier):
        neighbours = adjacency[frontier].ravel()
        frontier = np.unique(neighbours[~seen[neighbours]])
        seen[frontier] = True
    return indices[seen[:-1]]


def triangles_for(part, selector):
    """Resolve a JSON selection to a 1-D array of local triangle indices."""
    mesh = np.asarray(part['mesh'])
    if not isinstance(selector, dict):
        raise ValueError('面选择器格式不正确')
    kind = selector.get('type')
    if selector.get('tag') and selector['tag'] != mesh_tag(part):
        raise ValueError('网格已更改，请重新选择表面后再计算')
    if kind == 'all':
        return np.arange(len(mesh), dtype=np.int32)
    if kind == 'cad':
        ids = part.get('face_ids')
        if ids is None:
            raise ValueError('缓存不包含 CAD 面编号，请重新导入 STEP 或改用连通选面')
        ids = np.asarray(ids)
        idx = _ordinal(selector.get('id'), int(ids.max())+1, 'CAD 面编号')
        mask = ids == idx
    elif kind in ('plane', 'smooth', 'triangle'):
        seed = _ordinal(selector.get('seed'), len(mesh), '局部三角片编号')
        if kind == 'triangle':
            return np.array([seed], np.int32)
        angle = number(selector.get('angle', 5.), 0., 180., '相邻面法线夹角')
        return _group(mesh, seed, kind == 'plane', angle)
    else:
        raise ValueError('未知的面选择方式')
    result = np.flatnonzero(mask).astype(np.int32)
    if not len(result):
        raise ValueError('当前网格没有匹配的面，请重新选择')
    return result


def _rules(part, material):
    rules = material.get('surfaces', [])
    if not isinstance(rules, list):
        raise ValueError('表面覆盖必须为列表')
    for index, rule in enumerate(rules, 1):
        try:
            if not isinstance(rule, dict) or rule.get('mode') not in ('interface', 'coat'):
                raise ValueError('边界模式应为原界面或不透光涂层')
            if not isinstance(rule.get('name', ''), str):
                raise ValueError('表面名称须为文本')
            props = dict(mode=rule['mode'],
                         rho=number(rule.get('rho', .8), 0., 1., '涂层反射率'),
                         specular=number(rule.get('specular', .05), 0., 1., '镜面占比'),
                         roughness=number(rule.get('roughness', 0.), 0., 45., '微法线 RMS 角'),
                         curve=validate_curve(rule.get('curve', [])))
            yield triangles_for(part, rule.get('selector')), props
        except ValueError as exc:
            raise ValueError(f"{part.get('name','')} 第 {index} 条表面覆盖无效，{exc}") from exc


def validate_surfaces(part, material):
    number(material.get('roughness', 0.), 0., 45., '微法线 RMS 角')
    validate_curve(material.get('curve', []))
    for _ in _rules(part, material):
        pass


def pack_surfaces(part, material):
    """Each triangle holds -1 (inherit) or the index of its last matching rule."""
    indices = np.full(len(part['mesh']), -1, np.int32)
    attributes = []
    for selected, props in _rules(part, material):
        indices[selected] = len(attributes)
        attributes.append(props)
    return indices, attributes
