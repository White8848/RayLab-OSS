"""Fit one editable, structure-avoiding UV loop to a planar CAD face."""
from dataclasses import dataclass

import numpy as np
from contourpy import contour_generator
from matplotlib.path import Path
from PIL import Image, ImageDraw

from contour_io import normalize_contour
from optimize_mesh import PlaneDomain, _orient


@dataclass(frozen=True)
class FitResult:
    points: np.ndarray
    area_mm2: float
    components: int
    cuts: int
    preview: tuple


def _blockers(domain, outward, inward, wall):
    """Inverse of Patch.limits. Include thin ribs that project to a line.

    The search conservatively uses the nearest axial extent of the *whole*
    triangle. Use the same footprint here, including the opposite face of
    the same part for the wall check. Allow only float32 mesh roundoff.
    """
    eps = domain._eps
    plus, minus = max(0., outward - 2*eps), max(0., inward - 2*eps)
    corners = domain._uv.min(0), domain._uv.max(0)
    for i, (tri, lo, hi) in enumerate(domain._projections):
        own = i == domain._index
        z = tri[:, :, 2]
        low, high = z.min(1), z.max(1)
        block = ((plus > 0) & (high >= -eps) & (low < plus + eps))
        block |= ((minus > 0) & (low <= eps) & (high > -minus - eps - (wall if own else 0.)))
        if own and wall > eps:
            block |= (low <= eps) & (high > eps - wall)
        block &= ((hi >= corners[0]) & (lo <= corners[1])).all(1)
        if block.any():
            yield tri[block, :, :2]


def _distance(mask, radius):
    """Euclidean distance in pixels, truncated beyond the fitting band."""
    x = np.arange(mask.shape[1], dtype=np.int32)
    left = x - np.maximum.accumulate(np.where(mask, x, -radius), axis=1)
    right = np.minimum.accumulate(np.where(mask, x, x[-1]+radius)[:, ::-1], axis=1)[:, ::-1] - x
    horizontal = np.minimum(left, right)**2
    value = horizontal.copy()
    for s in range(1, min(radius+1, len(value))):
        np.minimum(value[s:], horizontal[:-s] + s*s, out=value[s:])
        np.minimum(value[:-s], horizontal[s:] + s*s, out=value[:-s])
    return np.sqrt(value)


def _raster(domain, triangles, limit, clearance):
    """A raster only proposes candidates. All final tests use original edges."""
    low, high = domain._uv.min(0), domain._uv.max(0)
    if 2 * clearance >= (high - low).min():
        raise ValueError('避让间距超过所选平面的可用宽度。')
    if limit is not None:
        low = np.maximum(low, limit.min(0) - clearance)
        high = np.minimum(high, limit.max(0) + clearance)
    if np.any(high - low <= 32 * domain._eps):
        raise ValueError('当前轮廓与所选平面没有可拟合的重叠区域。')
    step = max((high-low).max() / 480, 4 * domain._eps)
    origin = low - 2 * step
    width, height = np.ceil((high-low) / step).astype(int) + 5
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    u, v = origin[0] + x * step, origin[1] + y * step
    inside = domain._inside(u, v) >= 0
    pixels = Image.new('L', (width, height))
    draw = ImageDraw.Draw(pixels)
    for group in triangles:
        for p in np.rint((group-origin)/step).astype(np.int64).reshape(-1, 6).tolist():
            draw.polygon(p, fill=1, outline=1)
            # Explicitly draw all three edges even for zero-area projections.
            draw.line(p + p[:2], fill=1)
    for edge in np.rint((domain.info['outline']-origin)/step).astype(int).reshape(-1, 4).tolist():
        draw.line(edge, fill=1)
    blocked = ~inside | np.asarray(pixels, dtype=bool)
    gap = clearance / step
    field = _distance(blocked, int(np.ceil(gap)) + 8) - gap
    # Preview the physical exclusion and the requested gap separately. Do
    # not mark excluded portions of a user-supplied outline as obstacles.
    overlay = np.zeros(field.shape, dtype=np.uint8)
    overlay[inside & (field <= 0.)] = 1
    overlay[inside & blocked] = 2
    if limit is not None:
        outside = ~Path(limit).contains_points(np.column_stack([u.ravel(), v.ravel()]))
        overlay[outside.reshape(field.shape)] = 0
        field = np.minimum(field, _distance(outside.reshape(field.shape), 8))
    field[[0, -1], :] = field[:, [0, -1]] = 0
    extent = (u.min() - step/2, u.max() + step/2, v.min() - step/2, v.max() + step/2)
    return origin, step, field, (overlay, extent)


def _area(p):
    return abs(p[:, 0] @ np.roll(p[:, 1], -1) - p[:, 1] @ np.roll(p[:, 0], -1)) * .5


def _regions(field, level):
    points, offsets = contour_generator(z=field, fill_type='OuterOffset').filled(level, np.inf)
    rings = [[pts[i:j-1] for i, j in zip(idx, idx[1:])] for pts, idx in zip(points, offsets)]
    return sorted(rings, key=lambda r: _area(r[0]) - sum(_area(p) for p in r[1:]), reverse=True)


def _open_holes(field, level, rings):
    """Connect interior exclusions to the exterior by short undeformed slots."""
    if len(rings) == 1:
        return rings[0]
    image = Image.new('L', (field.shape[1], field.shape[0]))
    draw = ImageDraw.Draw(image)
    outer = rings[0]
    for hole in rings[1:]:
        # Approximately nearest points, with bounded working memory even on
        # a CAD face with many thousands of finely sampled boundary edges.
        a = outer[::max(1, len(outer)//1500)]
        b = hole[::max(1, len(hole)//400)]
        dist = (a[:, None, 0]-b[:, 0])**2 + (a[:, None, 1]-b[:, 1])**2
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        draw.line(np.rint(np.r_[a[i], b[j]]).astype(int).tolist(), fill=1, width=6)
    cut = field.copy()
    cut[np.asarray(image, dtype=bool)] = 0.
    for candidate in _regions(cut, level):
        if len(candidate) == 1 and Path(outer).contains_point(candidate[0][0], radius=.01):
            return candidate[0]
    raise ValueError('内部障碍过于密集，无法生成单条闭合轮廓。')


def _simplify(ring, tolerance):
    """Douglas–Peucker on the two arcs of a closed loop, in grid units."""
    p = np.vstack([ring, ring[0]])
    k = np.argmax(np.sum((ring-ring[0])**2, axis=1))
    keep = {0, k}
    stack = [(0, k), (k, len(ring))]
    while stack:
        i, j = stack.pop()
        if j <= i+1:
            continue
        ab = p[j] - p[i]
        ap = p[i+1:j] - p[i]
        t = np.clip((ap @ ab) / max(ab @ ab, 1.e-20), 0., 1.)
        d2 = np.sum((ap - t[:, None]*ab)**2, axis=1)
        k = d2.argmax()
        if d2[k] > tolerance**2:
            k += i + 1
            keep.add(k)
            stack.extend([(i, k), (k, j)])
    return p[sorted(keep)]


def _check_gap(loop, edges, gap):
    """Check every segment, including closest points between vertices."""
    a, b = edges.transpose(1, 0, 2)
    lo, hi = np.minimum(a, b), np.maximum(a, b)

    def near(p, u, v):
        d = v-u
        t = np.clip(((p-u)*d).sum(-1) / np.maximum((d*d).sum(-1), 1.e-30), 0., 1.)
        return np.any(((p-u-t[..., None]*d)**2).sum(-1) < gap**2)

    for p, q in zip(loop, np.roll(loop, -1, axis=0)):
        select = ((lo <= np.maximum(p, q)+gap) & (hi >= np.minimum(p, q)-gap)).all(1)
        if not select.any():
            continue
        x, y = a[select], b[select]
        if (np.any((_orient(p, q, x)*_orient(p, q, y) < 0) & (_orient(x, y, p)*_orient(x, y, q) < 0))
                or near(p, x, y) or near(q, x, y) or near(x, p, q) or near(y, p, q)):
            raise ValueError('拟合边缘未满足要求的避让间距。')


def fit_contour(parts, index, face, *, outward=.6, inward=.6, wall=.4, clearance=.2, contour=()):
    """Fit the largest usable simple outline. All lengths are millimetres."""
    values = (outward, inward, wall, clearance)
    if not np.isfinite(values).all() or min(values) < 0 or max(outward, inward) <= 0:
        raise ValueError('间距、壁厚和变形量应为非负有限值，至少允许一个方向变形。')
    limit = normalize_contour(contour) if len(contour) else None
    domain = PlaneDomain(parts, index, face)
    triangles = list(_blockers(domain, outward, inward, wall))
    origin, step, field, preview = _raster(domain, triangles, limit, clearance)
    edges = np.concatenate([domain.info['outline']] + [
        t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 2) for t in triangles])
    error = None
    # Allow extra room for simplification and float conversion. If a chord
    # cuts a corner, refit further inside instead of relaxing any constraint.
    for level, tolerance in ((1.65, 1.15), (2.65, 1.), (4.25, 1.5)):
        regions = _regions(field, level)
        if not regions:
            break
        for rings in regions:
            if _area(rings[0]) < 12:
                continue
            try:
                line = _open_holes(field, level, rings)
                loop = normalize_contour(origin + step * _simplify(line, tolerance))
                if limit is not None:
                    if not Path(limit).contains_points(loop).all():
                        raise ValueError('拟合结果超出当前轮廓。')
                    _check_gap(loop, np.stack([limit, np.roll(limit, -1, axis=0)], axis=1), domain._eps)
                _check_gap(loop, edges, max(clearance, 2*domain._eps))
                for resolution in (48, 96):
                    patch = domain.region_patch(loop, resolution)
                    plus, minus = patch.limits(outward, inward, wall)
                    if (max(plus, minus) <= 0 or plus < outward - 2*domain._eps
                            or minus < inward - 2*domain._eps):
                        raise ValueError('拟合范围内的间隙或壁厚不足。')
                    patch.deform([0., 0., 0.])
                return FitResult(loop, _area(loop), len(regions), len(rings)-1, preview)
            except ValueError as exc:
                error = exc
    reason = str(error) if error is not None else '没有足够的连续可用区域。'
    raise ValueError(reason + '请检查内凹、外凸、最小壁厚及避让间距，或换用局部轮廓。')
