"""Geometry-based detector and medium definitions, shared by all transports."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_INCIDENT_FACES = 512
# Limit the combined float64 fields to 128 MiB before worker copies and RGB outputs.
MAX_INCIDENT_CELLS = 16 * 1024**2
SCREEN_TOLERANCE = 1.e-6
SCREEN_GAP = 0.01  # mm, one position step in the workbench


def is_surface(low, high):
    """Keep the original detector plane tolerance, in millimetres."""
    return high - low > 1.e-4


def before_screen(cfg, low, high):
    center = cfg['detector']['XYZ'.index(cfg['axis'][1])]
    return (center - high if cfg['axis'][0] == '+' else low - center) > SCREEN_TOLERANCE


def watch_name(part, fid, used=()):
    """Stable default across single picks, batch picks and table edits."""
    title = f'零件 {part}  ·  CAD 面 {fid}'
    name, suffix = title, 2
    while name in used:
        name = f'{title} ({suffix})'
        suffix += 1
    return name


def surface_cell(a, b, c, start, m, cuts, node):
    """Walk the same split tree as the optical kernel. Also compiled into the viewport."""
    a, b, c = max(0., a), max(0., b), max(0., c)
    while m > 1:
        edge = cuts[node]
        if edge == 1:
            a, b, c = b, c, a
        elif edge == 2:
            a, b, c = c, a, b
        left = m // 2
        right = m - left
        total = a + b
        if b * m < total * left:
            b = b * m / left
            a = max(0., total - b)
            m = left
            node += 1
        else:
            a = a * m / right
            b = max(0., total - a)
            start += left
            node += left
            m = right
        if edge == 1:
            a, b, c = c, a, b
        elif edge == 2:
            a, b, c = b, c, a
    return start


def incident_limit(pixels):
    if type(pixels) is not int or not 3 <= pixels <= 2048:
        raise ValueError('每边像素数须为 3 至 2048 的整数')
    return min(MAX_INCIDENT_FACES, MAX_INCIDENT_CELLS // (pixels * pixels))


def incident_faces(cfg):
    """Keep the first face in the original project field for existing integrations."""
    first = cfg.get('incident_face')
    extra = cfg.get('extra_incident_faces', [])
    if not isinstance(extra, list) or (extra and first is None):
        raise ValueError('额外入射面需要先指定首个入射面')
    return [first, *extra] if first is not None else []


def set_incident_faces(cfg, faces):
    if faces:
        cfg['incident_face'] = faces[0].copy()
    else:
        cfg.pop('incident_face', None)
    if len(faces) > 1:
        cfg['extra_incident_faces'] = [face.copy() for face in faces[1:]]
    else:
        cfg.pop('extra_incident_faces', None)


def face_indices(parts, spec):
    if not isinstance(spec, dict):
        raise ValueError('未正确指定监测面')
    i, fid = spec.get('part'), spec.get('id')
    if type(i) != int or not 0 <= i < len(parts) or type(fid) != int or fid < 0:
        raise ValueError('监测面的零件或 CAD 面号不合法')
    ids = parts[i].get('face_ids')
    if ids is None or np.shape(ids) != (len(parts[i]['mesh']),):
        raise ValueError('监测面需要带 CAD 面号的网格')
    idx = np.flatnonzero(ids == fid)
    if not len(idx):
        raise ValueError(f'零件 {i} 不存在 CAD 面 {fid}')
    return i, idx


@dataclass(frozen=True)
class ScreenConflict:
    axis: int
    target: float
    message: str
    details: str
    faces: tuple
    aux_target: float | None


def _screen_move(cfg, edge, faces):
    letter = cfg['axis'][1]
    axis = 'XYZ'.index(letter)
    sign = 1 if cfg['axis'][0] == '+' else -1
    current = cfg['detector'][axis]
    target = round(edge + sign * SCREEN_GAP, 9)
    aux, aux_target = cfg.get('aux_screen'), None
    if aux and (aux['center'][axis] - target) * sign < 0:
        # Leave a legal auxiliary screen in place. If overtaken, keep its relative spacing.
        gap = (aux['center'][axis] - current) * sign
        aux_target = target + sign * (gap if gap >= 0 else SCREEN_GAP)
    subject = f'{len(faces)} 个入射面与主屏冲突' if faces else '主屏未越过装配外沿'
    message = (f'{subject}。当前 {letter} = {current:.9g} mm，'
               f'{cfg["axis"]} 边界 {edge:.9g} mm，建议移至 {target:.9g} mm。')
    if aux_target is not None:
        message += f'辅助屏将同步移至 {aux_target:.9g} mm。'
    details = [message, f'主屏应沿 {cfg["axis"]} 超出边界，保留大于 {SCREEN_TOLERANCE:g} mm 的空气间距。']
    details.extend(f'零件 {part} · 面 {fid}' for part, fid in faces)
    return ScreenConflict(axis, target, message, '\n'.join(details), tuple(faces), aux_target)


def screen_conflict(cfg, parts, faces=None):
    """Report only incident maps. Whole-face flux monitors need no screen clearance."""
    axis = 'XYZ'.index(cfg['axis'][1])
    positive = cfg['axis'][0] == '+'
    conflicts = {}
    for spec in incident_faces(cfg) if faces is None else faces:
        part, indices = face_indices(parts, spec)
        z = np.asarray(parts[part]['mesh'])[indices, :, axis]
        low, high = float(z.min()), float(z.max())
        if not before_screen(cfg, low, high):
            conflicts[part, spec['id']] = high if positive else low
    if not conflicts:
        return None
    edge = (max if positive else min)(conflicts.values())
    return _screen_move(cfg, edge, conflicts)


def screen_clearance(cfg, parts):
    """Before the first map is bound, suggest a position outside the active assembly."""
    if not parts:
        return None
    if cfg.get('incident_face'):
        return screen_conflict(cfg, parts)
    axis = 'XYZ'.index(cfg['axis'][1])
    positive = cfg['axis'][0] == '+'
    bounds = [float(part['bbox'][int(positive)][axis])
              for part, material in zip(parts, cfg['materials']) if material['kind'] != 'ignore']
    if not bounds:
        return None
    edge = (max if positive else min)(bounds)
    return None if before_screen(cfg, edge, edge) else _screen_move(cfg, edge, ())


def move_screen_outside(cfg, conflict):
    """Apply an explicit repair to the editable copy, never to solver inputs implicitly."""
    cfg['detector'] = list(cfg['detector'])
    cfg['detector'][conflict.axis] = conflict.target
    if conflict.aux_target is not None:
        center = list(cfg['aux_screen']['center'])
        center[conflict.axis] = conflict.aux_target
        cfg['aux_screen'] = dict(cfg['aux_screen'], center=center)


def check_transport(cfg, parts):
    mats = cfg['materials']
    def check(i, glass=False):
        if type(i) != int or not 0 <= i < len(parts) or mats[i]['kind']=='ignore':
            raise ValueError('无效的介质或接收面，不能选择被忽略的零件')
        if glass and mats[i]['kind'] != 'glass':
            raise ValueError('光源初始介质和外层介质必须是透明零件')
    for lamp in [cfg, *cfg.get('extra_sources',[])]:
        src = lamp.get('source_medium',-1)
        if type(src)!=int or src != -1:
            check(src,True)
    for i,m in enumerate(mats):
        if m.get('interface','fresnel') not in ('ideal','fresnel'):
            raise ValueError('未知的透射界面类型')
        chain = {i}
        j = m.get('parent',-1)
        while type(j)!=int or j!=-1:
            check(j,True)
            if j in chain:
                raise ValueError('嵌套介质不能循环引用')
            chain.add(j)
            j=mats[j].get('parent',-1)
    pairs=set()
    for link in cfg.get('contacts',[]):
        i,j=link['a'],link['b']
        check(i); check(j)
        if not any(mats[k]['kind']=='glass' for k in (i,j)):
            raise ValueError('接触对至少要有一个透光零件')
        pair=tuple(sorted((i,j)))
        if i==j or pair in pairs or link['mode'] not in ('air','bonded'):
            raise ValueError('重复或无效的接触对')
        pairs.add(pair)
    incident = incident_faces(cfg)
    if incident and len(incident) > incident_limit(cfg['pixels']):
        raise ValueError(f"每边 {cfg['pixels']} 像素时最多支持 {incident_limit(cfg['pixels'])} 个入射面，"
                         "请降低每边像素数或减少入射面。")
    watched=cfg.get('watch_faces',[])
    if len(watched) > 512:
        raise ValueError('监测面数量不能超过 512 个。')
    axis='XYZ'.index(cfg['axis'][1])
    for is_incident, faces in [(True, incident), (False, watched)]:
        planes = set()
        for f in faces:
            i, idx = face_indices(parts, f)
            check(i)
            token = i, f['id']
            if token in planes:
                raise ValueError('同一入射面重复绑定' if is_incident else '同一监测面重复绑定')
            planes.add(token)
            if is_incident:
                z = np.asarray(parts[i]['mesh'])[idx, :, axis]
                low, high = float(z.min()), float(z.max())
                if not before_screen(cfg, low, high):
                    conflict = screen_conflict(cfg, parts, incident)
                    raise ValueError(f"零件 {i} · 面 {f['id']} 须位于主出射屏内侧并保留空气间距。"
                                     + conflict.message)
                if is_surface(low, high):
                    from surface_receiver import facets
                    facets(parts[i], f, idx, cfg['pixels'])
    aux=cfg.get('aux_screen')
    if aux:
        c=np.asarray(aux['center'],float)
        sign=1 if cfg['axis'][0]=='+' else -1
        if c.shape!=(3,) or not np.all(np.isfinite(c)) or not 0 < aux['width'] < np.inf or (c[axis]-cfg['detector'][axis])*sign < 0:
            raise ValueError('辅助屏应在主出射屏外侧，尺寸须为正')
    names=[f.get('name') for f in watched+([aux] if aux else [])]
    if any(not isinstance(x,str) or not x.strip() for x in names) or len(names)!=len(set(names)):
        raise ValueError('监测面和辅助屏名称须非空且唯一')

def pack_transport(cfg,parts,selected):
    check_transport(cfg,parts)
    slots={}
    count=0
    for i,mesh in selected:
        slots[i]=count
        count+=len(mesh)
    incident = incident_faces(cfg)
    watch=cfg.get('watch_faces',[])
    tags=np.zeros(count if incident or watch else 0,np.uint32)
    # Independent one-based slots allow the same triangle to feed both measurements.
    surfaces = []
    axis = 'XYZ'.index(cfg['axis'][1])
    for k, f in enumerate(incident):
        i, ids = face_indices(parts, f)
        z = np.asarray(parts[i]['mesh'])[ids, :, axis]
        tag = (k+1) << 16
        surface = None
        if is_surface(float(z.min()), float(z.max())):
            from surface_receiver import layout
            surface = layout(parts[i], f, ids, cfg['pixels'])
            ids = surface['triangles']
            tag |= 0x80000000
        tags[ids+slots[i]] |= np.uint32(tag)
        surfaces.append(surface)
    for k,f in enumerate(watch):
        i,ids=face_indices(parts,f)
        tags[ids+slots[i]] |= k+1
    branches = sum(len(s['cuts']) for s in surfaces if s is not None)
    if any(s is not None for s in surfaces):
        # Only the surface mode needs the three extra per-triangle tables.
        # The native kernels use 32-bit absolute offsets into this buffer.
        if 4 * count + branches > 0xffffffff:
            raise ValueError('装配网格过大，无法建立表面照度索引')
        packed = np.zeros(4 * count + branches, np.uint32)
        packed[:count] = tags
        tags = packed
        offset = 4 * count
        for face, surface in zip(incident, surfaces):
            if surface is None:
                continue
            idx = surface['triangles'].astype(np.int64) + slots[face['part']]
            tags[count + idx] = surface['starts']
            tags[2*count + idx] = surface['counts']
            tags[3*count + idx] = offset + surface['starts'].astype(np.int64) - np.arange(len(idx))
            cuts = surface['cuts']
            tags[offset:offset+len(cuts)] = cuts
            offset += len(cuts)
    links=cfg.get('contacts',[])
    # Compact lists of triangles intersecting the opposite part's bounding box.
    # The actual coplanarity and barycentric test is performed at the ray hit.
    bounds={}
    def box(i):
        if i not in bounds:
            mesh=np.asarray(parts[i]['mesh'])
            bounds[i]=mesh.min((0,1)),mesh.max((0,1))
        return bounds[i]
    records=np.zeros((len(links),7),np.uint32)
    indices=[]
    for k,link in enumerate(links):
        a,b=link['a'],link['b']
        records[k,:3]=a,b,int(link['mode']=='air')
        for col,i,j in [(3,a,b),(5,b,a)]:
            lo,hi=box(j);tri=np.asarray(parts[i]['mesh'])
            ids=np.flatnonzero(((tri.max(1)>=lo-2e-5)&(tri.min(1)<=hi+2e-5)).all(1))
            if not len(ids):
                raise ValueError(f'接触对 {a} / {b} 无重合区域，分离件应使用实际空气距离')
            records[k,col:col+2]=len(links)*7+len(indices),len(ids)
            indices.extend((ids+slots[i]).tolist())
    return tags, np.r_[records.ravel(), np.asarray(indices, dtype=np.uint32)], surfaces
