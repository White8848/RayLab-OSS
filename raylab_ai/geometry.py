"""Local, solid CAD edits on planar covers. Work from a fresh source on every trial."""

import io
import math
import sys
from pathlib import Path

import numpy as np

from step_loader import _instances, load_step, _VENDOR


def _solid(shape):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.BRepCheck import BRepCheck_Analyzer

    it = TopExp_Explorer(shape, TopAbs_SOLID)
    if not it.More():
        raise ValueError("CAD 操作未生成实体")
    solid = it.Current()
    it.Next()
    if it.More() or not BRepCheck_Analyzer(solid).IsValid():
        raise ValueError("CAD 操作须产生一个有效、封闭的实体")
    return solid


def _volume(solid):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, props, 1.0e-7, True, False)
    return abs(props.Mass())


def write_step(solid, dest):
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Message import Message, Message_Fail

    writer = STEPControl_Writer()
    buf = io.BytesIO()
    # The native writer's transfer banner would corrupt JSON protocol framing.
    printers = [(p, p.GetTraceLevel()) for p in Message.DefaultMessenger_s().Printers()]
    try:
        for p, _ in printers:
            p.SetTraceLevel(Message_Fail)
        if (
            writer.Transfer(solid, STEPControl_AsIs) != IFSelect_RetDone
            or writer.WriteStream(buf) != IFSelect_RetDone
        ):
            raise ValueError("STEP 写出失败")
    finally:
        for p, level in printers:
            p.SetTraceLevel(level)
    Path(dest).write_bytes(buf.getvalue())


def faces(part):
    ids = part.get("face_ids")
    if ids is None:
        return []
    mesh = part["mesh"]
    out = []
    for k in np.unique(ids):
        if k < 0:
            continue
        tri = mesh[ids == k].astype(float)
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas = np.linalg.norm(cross, axis=1)
        if not areas.sum():
            continue
        out.append(
            dict(
                id=int(k),
                area_mm2=float(areas.sum() / 2),
                center_mm=np.average(tri.mean(1), axis=0, weights=areas).tolist(),
                normal=(cross.sum(0) / areas.sum()).tolist(),
                bbox_mm=[tri.min((0, 1)).tolist(), tri.max((0, 1)).tolist()],
            )
        )
    return sorted(out, key=lambda f: -f['area_mm2'])


def _match(old, new, face_id):
    a = next((f for f in faces(old) if f['id'] == face_id), None)
    if a is None:
        raise ValueError("原始评价面不存在")
    hits = [
        f['id']
        for f in faces(new)
        if abs(a['area_mm2'] - f['area_mm2']) <= max(0.005, a['area_mm2'] * 0.0003)
        and np.allclose(a['bbox_mm'], f['bbox_mm'], atol=0.002, rtol=0)
        and np.allclose(a['normal'], f['normal'], atol=0.001, rtol=0)
        and np.allclose(a['center_mm'], f['center_mm'], atol=0.002, rtol=0)
    ]
    if len(hits) != 1:
        raise ValueError("改型后无法唯一重定位原 CAD 面，请检查几何或重新选面")
    return hits[0]


def _clearance(parts, index, x, n, radius, depth, gap):
    # Conservative cylinder against triangle projections in its axial slab.
    # Clip crossing triangles first, especially large oblique PCB faces.
    uv = np.delete(np.eye(3), np.argmax(abs(n)), axis=0)
    for i, p in enumerate(parts):
        if i == index:
            continue
        rel = p['mesh'].astype(float) - x
        z = rel @ n
        rel = rel[(z.min(1) <= gap) & (z.max(1) >= -depth - gap)]
        if not len(rel):
            continue
        for direction, offset in ((n, gap), (-n, depth + gap)):
            d = rel @ direction - offset
            keep = (d <= 0).all(1)
            clipped = []
            for tri, ds in zip(rel[~keep], d[~keep]):
                poly = []
                for k in range(3):
                    if (ds[k - 1] <= 0) != (ds[k] <= 0):
                        poly.append(tri[k - 1] + (tri[k] - tri[k - 1]) * ds[k - 1] / (ds[k - 1] - ds[k]))
                    if ds[k] <= 0:
                        poly.append(tri[k])
                clipped.extend([[poly[0], poly[k - 1], poly[k]] for k in range(2, len(poly))])
            rel = np.concatenate([rel[keep], np.asarray(clipped).reshape(-1, 3, 3)])
        if not len(rel):
            continue
        a = rel @ uv.T
        e = np.roll(a, -1, axis=1) - a
        u = np.clip(-(a * e).sum(2) / np.maximum((e * e).sum(2), 1.0e-24), 0, 1)
        dist = np.linalg.norm(a + u[:, :, None] * e, axis=2)
        sign = a[:, :, 0] * e[:, :, 1] - a[:, :, 1] * e[:, :, 0]
        inside = ((sign > 0).all(1) | (sign < 0).all(1)).any()
        if inside or dist.min() <= radius + gap:
            raise ValueError(f"改型包络可能与 {p['name']} 干涉或间距不足，请缩小尺寸")


def _feature(center, n, h, v, radius, depth, spec):
    from OCP.gp import gp_Pnt, gp_Dir, gp_Ax1, gp_Vec
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol, BRepPrimAPI_MakePrism

    shape = spec.get('shape', 'frustum')
    if shape == 'profile':
        profile = np.array(spec['profile'], float)
    elif shape == 'asphere':
        t = np.linspace(0, 1, 13)
        profile = np.stack((t, (1 - t * t) ** spec.get('power', 2.0)), axis=1)
    else:
        b = spec.get('flat_fraction', 0.45)
        profile = np.array([(0, 1)] + ([(b, 1)] if 0 < b < 1 else []) + [(1, float(b == 1))])
    r, d = profile.T
    if r[0] != 0 or r[-1] != 1 or np.any(np.diff(r) <= 0) or d.max() != 1 or np.any(d[1:-1] <= 0):
        raise ValueError("径向截面须从 0 严格递增至 1，相对高度峰值为 1，内部高度须为正")
    r, d = r * radius, d * depth
    points = list(zip(r, d)) + [(radius, -0.04), (0.0, -0.04)]
    poly = BRepBuilderAPI_MakePolygon()

    def xyz(u, w, y):
        return gp_Pnt(*(center + u * h + w * v - y * n))

    if shape == 'prism':
        w = spec['length_mm']
        for i, y in [(-radius, -0.04), (-radius, 0), (0.0, depth), (radius, 0), (radius, -0.04)]:
            poly.Add(xyz(i, -0.5 * w, y))
    else:
        for i, y in points:
            poly.Add(xyz(i, 0, y))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    if shape == 'prism':
        return _solid(BRepPrimAPI_MakePrism(face, gp_Vec(*(w * v))).Shape()), radius * w * depth
    a, b = r[:-1], r[1:]
    expected = math.pi / 3 * np.sum((b - a) * ((2 * a + b) * d[:-1] + (a + 2 * b) * d[1:]))
    ax = gp_Ax1(gp_Pnt(*center), gp_Dir(*n))
    return _solid(BRepPrimAPI_MakeRevol(face, ax, True).Shape()), float(expected)


def edit(cfg, parts, index, spec, dest):
    """Replace only one part, remap surviving faces, check STEP round trip and envelope."""
    if str(_VENDOR) not in sys.path and _VENDOR.is_dir():
        sys.path.insert(0, str(_VENDOR))
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut
    from assembly_gpu import basis
    from assembly import face_mask

    src = Path(spec['step'])
    shapes = list(_instances(src))
    if spec.get('solid', 0) >= len(shapes):
        raise ValueError("STEP 实体索引越界")
    solid = _solid(shapes[spec.get('solid', 0)][1])
    old = parts[index]
    vol0 = _volume(solid)
    if not math.isclose(vol0, old['volume'], abs_tol=0.002, rel_tol=0.00002):
        raise ValueError("源 STEP 与指定零件体积不一致")
    n, h, v = basis(cfg['axis'])
    x = np.array(spec['center_mm'], float)
    height = spec['height_mm']
    if abs(height) < 0.005:
        raise ValueError("改型绝对高度须至少 0.005 mm，原始结构请省略 geometry")
    s = 1 if height > 0 else -1
    thickness = spec['thickness_mm']
    minimum = thickness + min(0, height)
    if minimum < spec.get('min_wall_mm', 0.4) or thickness <= 0.05:
        raise ValueError("局部剩余标称壁厚未达限值")
    rad = spec['radius_mm']
    free = spec.get('shape') == 'freeform'
    if not free and any(
        k in spec
        for k in ('control', 'rotation_deg', 'radius_v_mm', 'local_deflection_mm', 'local_angle_rad')
    ):
        raise ValueError('非自由曲面不接受控制网、旋转角或第二半宽')
    bound = math.hypot(rad, 0.5 * spec.get('length_mm', 0)) if spec.get('shape') == 'prism' else rad
    if free:
        from .freeform import feature, data, locate, refine

        if ('local_deflection_mm' in spec) != ('local_angle_rad' in spec):
            raise ValueError('局部弦高和角度须同时指定')
        bound = float(np.linalg.norm(data(spec)[0]))
    rows, cols = spec.get('rows', 1), spec.get('columns', 1)
    pitch = spec.get('pitch_mm', 0)
    if rows * cols == 1 and 'pitch_mm' in spec:
        raise ValueError('阵列间距只能用于多个特征')
    if rows * cols > 64 or (rows * cols > 1 and pitch <= 2 * bound):
        raise ValueError("阵列超过 64 个或特征包络相交")
    if spec.get('shape') != 'frustum' and 'flat_fraction' in spec and 'shape' in spec:
        raise ValueError('flat_fraction 只适用于 frustum')
    for key, kind in [('profile', 'profile'), ('length_mm', 'prism'), ('power', 'asphere')]:
        if (key in spec and spec.get('shape') != kind) or (
            key not in spec and spec.get('shape') == kind and key != 'power'
        ):
            raise ValueError(f'{key} 与形状 {kind} 不匹配')
    # Validate actual wall section along the optical axis at every feature centre.
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Lin, gp_Pnt, gp_Dir

    ray = IntCurvesFace_ShapeIntersector()
    ray.Load(solid, 1e-7)
    total = 0.0
    centers = []
    for i in range(rows):
        for j in range(cols):
            center = x + pitch * ((i - (rows - 1) / 2) * v + (j - (cols - 1) / 2) * h)
            ray.Perform(gp_Lin(gp_Pnt(*center), gp_Dir(*n)), -0.05, thickness + 0.05)
            hits = sorted({round(ray.WParameter(q + 1), 4) for q in range(ray.NbPnt())})
            if len(hits) != 2 or not np.allclose(hits, [0, thickness], atol=0.0002, rtol=0):
                raise ValueError(f"指定位置内外面与标称壁厚不符，交点 {hits}")
            if free:
                centers.append(center)
                insert, dv = feature(parts, index, center, n * s, h, v, spec)
            else:
                if s > 0:
                    _clearance(parts, index, center, n, bound, height, spec.get('gap_mm', 0.05))
                insert, dv = _feature(center, n * s, h, v, rad, abs(height), spec)
            op = (BRepAlgoAPI_Fuse if s > 0 else BRepAlgoAPI_Cut)(solid, insert)
            if not op.IsDone():
                raise ValueError("CAD 布尔操作失败")
            solid = _solid(op.Shape())
            total += s * dv
    volume = _volume(solid)
    if abs(volume - vol0 - total) > max(0.0002, abs(total) * 0.0002):
        raise ValueError("特征超出有效平面或与其他结构相交，CAD 体积不符")
    write_step(solid, dest)
    reloaded = load_step(dest, spec.get('deflection_mm', 0.008), spec.get('angle_rad', 0.13))
    if len(reloaded) != 1:
        raise ValueError("STEP 回读未得到单个实体")
    new = reloaded[0]
    if new['patched'] or abs(new['volume'] - volume) > max(0.0001, volume * 1.0e-5):
        raise ValueError(
            f"STEP 回读体积或封闭性检查失败，体积差 {new['volume']-volume:.7g} mm³，补片 {new['patched']}"
        )
    new['name'] = old['name']
    features = {}
    if free:
        ids = [locate(new, center, n, h, v, spec) for center in centers]
        if 'local_deflection_mm' in spec:
            refine(dest, new, ids, spec)
            if ids != [locate(new, center, n, h, v, spec) for center in centers]:
                raise ValueError('局部加密后 CAD 面映射不一致')
        features = dict(
            freeform_faces=ids,
            control_shape=list(data(spec)[1].shape),
            freeform_triangles=int(np.isin(new['face_ids'], ids).sum()),
            clearance_checked_mm=spec.get('gap_mm', 0.05) if s > 0 else None,
        )
    result = list(parts)
    result[index] = new
    remap = {}

    def remap_id(key):
        if key not in remap:
            remap[key] = _match(old, new, key)
        return remap[key]

    if cfg.get('roi_mode') == 'face' and cfg['roi_face']['part'] == index:
        previous = face_mask(cfg, parts)
        cfg['roi_face']['id'] = remap_id(cfg['roi_face']['id'])
        if not np.array_equal(previous, face_mask(cfg, result)):
            raise ValueError("改型后评价区像素发生变化")
    from transport_config import incident_faces
    for extra in [*incident_faces(cfg), *cfg.get('watch_faces', [])]:
        if extra and extra['part'] == index:
            extra['id'] = remap_id(extra['id'])
    for rule in cfg['materials'][index].get('surfaces', []):
        pick = rule['selector']
        if pick.get('tag') or pick['type'] not in ('cad', 'all'):
            raise ValueError('原网格上的局部表面须在改型后重新选择')
        if pick['type'] == 'cad':
            pick['id'] = remap_id(pick['id'])
    return result, dict(
        part=index,
        original_mm3=vol0,
        delta_mm3=volume - vol0,
        expected_mm3=total,
        volume_mm3=volume,
        nominal_min_wall_mm=minimum,
        features=rows * cols,
        remapped_faces={str(k): v for k, v in remap.items()},
        readback_delta_mm3=new['volume'] - volume,
        triangles=len(new['mesh']),
        patches=new['patched'],
        step_readback=True,
        **features,
    )
