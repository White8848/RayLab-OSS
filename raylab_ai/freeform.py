"""Clamped tensor-product spline inserts in the optical tangent frame (mm)."""

import math
import numpy as np


def knots(n):
    return np.r_[np.zeros(3), np.linspace(0.0, 1.0, n - 2), np.ones(3)]


def basis(n, coord):
    """Cubic B-spline evaluation. Coordinates are fractions of the side length."""
    k = knots(n)
    t = np.clip(np.asarray(coord, float).reshape(-1, 1), 0.0, 1.0)
    b = ((k[:-1] <= t) & (t < k[1:])).astype(float)
    for p in (1, 2, 3):
        d = k[p:] - k[:-p]
        a = (t - k[:-p]) / np.where(d > 0, d, 1.0)
        b = a[:, :-1] * b[:, :-1] + (1 - a[:, 1:]) * b[:, 1:]
    b[t[:, 0] == 1, -1] = 1.0
    return b


def greville(n):
    k = knots(n)
    return sum(k[i : n + i] for i in (1, 2, 3)) / 3.0


def axes(h, v, angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return c * h + s * v, c * v - s * h


def variable(geo, field, values):
    """Check names and matrix coordinates in either an edit or a study."""
    if field not in ('radius_v_mm', 'rotation_deg') and not field.startswith('pole.'):
        return False
    if geo.get('shape') != 'freeform':
        raise ValueError('自由曲面变量须配合 freeform 使用')
    if field.startswith('pole.'):
        tok = field.split('.')
        a = geo.get('control', [])
        if len(tok) != 3 or any(not t.isdecimal() or str(int(t)) != t for t in tok[1:]):
            raise ValueError('控制点格式应为 geometry.pole.i.j')
        i, j = map(int, tok[1:])
        if not 0 < i < len(a) - 1 or not 0 < j < len(a[i]) - 1 or not 0 < min(values) <= max(values) <= 1:
            raise ValueError('只允许优化内部控制点，相对高度须在 (0,1] 内')
    if field == 'radius_v_mm' and min(values) < 0.005:
        raise ValueError('第二半宽过小')
    if field == 'rotation_deg' and max(map(abs, values)) > 360:
        raise ValueError('旋转角须在 ±360° 内')
    return True


def data(spec):
    if 'control' not in spec or 'radius_v_mm' not in spec:
        raise ValueError('freeform 须提供 control 和 radius_v_mm')
    a = np.asarray(spec['control'], float)
    if (
        a.ndim != 2
        or min(a.shape) < 4
        or max(a.shape) > 25
        or not np.all(np.isfinite(a) & (a > 0) & (a <= 1))
    ):
        raise ValueError('控制网须为 4 至 25 行、列的矩形，各相对高度在 (0,1] 内')
    if np.any(a[[0, -1], :] != a[0, 0]) or np.any(a[:, [0, -1]] != a[0, 0]):
        raise ValueError('外圈控制点须等高，以形成封闭直边')
    d = abs(spec['height_mm']) * a
    if d[0, 0] < 0.005:
        raise ValueError('自由曲面边缘高度须至少 0.005 mm')
    return np.array([spec['radius_mm'], spec['radius_v_mm']]), d


def slopes(r, d):
    limits = []
    for a, b in zip((d, d.T), r):
        k = knots(len(a))
        limits.append(np.max(abs(np.diff(a, axis=0)) * 3 / (2 * b * (k[4:-1] - k[1:-4])[:, None])))
    return np.array(limits)


def clearance(parts, index, center, n, u, v, r, d, gap):
    """Reject uncertain separations. Bound the spline over each obstacle triangle's
    projected box expanded by gap, with global derivative bounds and subdivision."""
    L = slopes(r, d)
    for i, part in enumerate(parts):
        if i == index:
            continue
        t = (part['mesh'].astype(float) - center) @ np.stack((u, v, -n), axis=1)
        for level in range(40):
            lo, hi = t.min(1), t.max(1)
            use = (
                (hi[:, 2] >= -gap)
                & (lo[:, 2] <= d.max() + gap)
                & np.all((hi[:, :2] >= -r - gap) & (lo[:, :2] <= r + gap), axis=1)
            )
            t = t[use]
            if not len(t):
                break
            a = np.maximum(lo[use, :2] - gap, -r)
            b = np.minimum(hi[use, :2] + gap, r)
            x, y = ((a + b) * 0.25 / r + 0.5).T
            z = np.sum((basis(len(d), x) @ d) * basis(d.shape[1], y), axis=1)
            keep = lo[use, 2] <= z + (b - a) @ L * 0.5 + gap + 1.0e-6
            t = t[keep]
            if not len(t):
                break
            edges = np.roll(t, -1, axis=1) - t
            sizes = np.sum(edges**2, axis=2)
            if len(t) > 100000 or np.min(sizes.max(1)) < 0.005**2:
                raise ValueError(f"自由曲面可能与 {part['name']} 干涉或间距不足")
            j = sizes.argmax(1)
            p, q, w = t[np.arange(len(t))[:, None], (j[:, None] + np.arange(3)) % 3].transpose(1, 0, 2)
            m = (p + q) * 0.5
            t = np.concatenate([np.stack((p, m, w), 1), np.stack((m, q, w), 1)])
        else:
            raise ValueError('无法确认自由曲面装配间隙')


def feature(parts, index, center, n, h, v, spec):
    from OCP.gp import gp_Pnt

    try:
        from OCP.collections import (
            Array2_gp_Pnt as TColgp_Array2OfPnt,
            Array1_double as TColStd_Array1OfReal,
            Array1_int as TColStd_Array1OfInteger,
        )
    except ImportError:
        from OCP.TColgp import TColgp_Array2OfPnt
        from OCP.TColStd import TColStd_Array1OfReal, TColStd_Array1OfInteger
    from OCP.Geom import Geom_BSplineSurface
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_Sewing,
        BRepBuilderAPI_MakeSolid,
    )
    from OCP.TopoDS import TopoDS
    from OCP.BRepLib import BRepLib
    from .geometry import _solid

    r, d = data(spec)
    u, v = axes(h, v, spec.get('rotation_deg', 0))
    if spec['height_mm'] > 0:
        clearance(parts, index, center, n, u, v, r, d, spec.get('gap_mm', 0.05))

    def xyz(x, y, z):
        return gp_Pnt(*(center + (2 * x - 1) * r[0] * u + (2 * y - 1) * r[1] * v - z * n))

    a, b = d.shape
    poles = TColgp_Array2OfPnt(1, a, 1, b)
    for i, x in enumerate(greville(a)):
        for j, y in enumerate(greville(b)):
            poles.SetValue(i + 1, j + 1, xyz(x, y, d[i, j]))

    def params(k):
        values = TColStd_Array1OfReal(1, k - 2)
        mult = TColStd_Array1OfInteger(1, k - 2)
        for i, x in enumerate(np.linspace(0, 1, k - 2), 1):
            values.SetValue(i, x)
            mult.SetValue(i, 4 if i in (1, k - 2) else 1)
        return values, mult

    ku, mu = params(a)
    kv, mv = params(b)
    surf = Geom_BSplineSurface(poles, ku, kv, mu, mv, 3, 3, False, False)
    sew = BRepBuilderAPI_Sewing(1.0e-6)
    sew.Add(BRepBuilderAPI_MakeFace(surf, 1.0e-7).Face())

    def planar(points):
        poly = BRepBuilderAPI_MakePolygon()
        for pt in points:
            poly.Add(pt)
        poly.Close()
        sew.Add(BRepBuilderAPI_MakeFace(poly.Wire(), True).Face())

    foot = [(0, 0), (1, 0), (1, 1), (0, 1)]
    bottom = [xyz(x, y, -0.04) for x, y in foot]
    top = [xyz(x, y, d[0, 0]) for x, y in foot]
    planar(bottom)
    for j in range(4):
        planar([bottom[j - 1], bottom[j], top[j], top[j - 1]])
    sew.Perform()
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(sew.SewedShape())).Solid()
    if not BRepLib.OrientClosedSolid_s(solid):
        raise ValueError('自由曲面实体未闭合')

    def weights(k):
        t = knots(k)
        return (t[4:] - t[:-4]) / 4

    return _solid(solid), float(4 * np.prod(r) * (weights(a) @ d @ weights(b)))


def locate(part, center, n, h, v, spec):
    """Identify the entire rectangular graph, without assuming a stable CAD face number."""
    r, d = data(spec)
    u, v = axes(h, v, spec.get('rotation_deg', 0))
    frame = np.stack((u, v, -n * np.sign(spec['height_mm'])), 1)
    local = (part['mesh'].astype(float) - center) @ frame
    ids = part['face_ids']
    candidates = []
    for fid in np.unique(ids[np.all(local[:, :, 2] >= d.min() - 1.0e-4, axis=1)]):
        tris = local[ids == fid]
        q = tris.reshape(-1, 3)
        if np.max(abs(q[:, :2].min(0) + r)) > 1.0e-4 or np.max(abs(q[:, :2].max(0) - r)) > 1.0e-4:
            continue
        # A fillet can trim one or more corners without affecting the bounding box.
        if any(
            np.min(np.linalg.norm(q[:, :2] - r * sign, axis=1)) > 1.0e-4
            for sign in ((-1, -1), (-1, 1), (1, -1), (1, 1))
        ):
            continue
        edges = tris[:, 1:, :2] - tris[:, :1, :2]
        area = np.abs(np.linalg.det(edges)).sum() / 2
        if not np.isclose(area, 4 * np.prod(r), rtol=1.0e-5, atol=1.0e-5):
            continue
        pts = np.unique(q, axis=0)
        x, y = (pts[:, :2] / (2 * r) + 0.5).T
        depth = np.sum((basis(len(d), x) @ d) * basis(d.shape[1], y), axis=1)
        if np.max(abs(depth - pts[:, 2])) < 1.0e-4:
            candidates.append(int(fid))
    if len(candidates) != 1 or candidates[0] < 0:
        raise ValueError('无法唯一定位与控制网一致的完整 CAD 自由曲面')
    return candidates[0]


def refine(path, part, face_ids, spec):
    """Re-mesh just the spline after STEP round trip. Preserve all adjacent triangles."""
    from step_loader import _instances, _triangulate, _closed_mesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    solid = next(_instances(path))[1]
    it = TopExp_Explorer(solid, TopAbs_FACE)
    ids = part['face_ids']
    keep = ~np.isin(ids, face_ids)
    meshes = [part['mesh'][keep]]
    labels = [ids[keep]]
    for i in range(max(face_ids) + 1):
        if i in face_ids:
            mesh = _triangulate(
                TopoDS.Face(it.Current()), spec['local_deflection_mm'], spec['local_angle_rad']
            )
            meshes.append(mesh)
            labels.append(np.full(len(mesh), i, np.int32))
        it.Next()
    mesh, patches, vol, groups = _closed_mesh(np.vstack(meshes), np.concatenate(labels))
    if patches or not vol > 0:
        raise ValueError('自由曲面局部加密后未闭合')
    part.update(mesh=mesh, mesh_volume=vol, face_ids=groups)
