"""C³ displacement on an elliptic or custom region of a planar CAD face."""
from copy import copy

import numpy as np

from step_loader import _border, _closed_mesh


SCALES = (1., .68, .4)
_KNOTS = np.square(SCALES)
# The peak of r (1-r²)^4 on [0,1] is at r=1/3. A unit tilt adds ±1 mm.
SLOPE_SCALE = 3. * (9. / 8.)**4


def _basis(t):
    # t is the squared distance in unit-ellipse coordinates.
    return np.maximum(0., 1. - np.asarray(t)[..., None] / _KNOTS) ** 4


def _weights(x, y):
    x, y = np.broadcast_arrays(x, y)
    basis = _basis(x*x + y*y)
    # Both signed terms share the fourth-order zero at the support boundary.
    tilt = SLOPE_SCALE * basis[..., :1] * np.stack([x, y], axis=-1)
    return np.concatenate([basis, tilt], axis=-1)


def _coefficients(coefficients):
    c = np.asarray(coefficients, dtype=float)
    if c.shape not in ((3,), (5,)) or not np.isfinite(c).all():
        raise ValueError('曲面需要三个高度系数，可另加两个倾斜系数，所有值均须为有限数。')
    return c


def height_at(coefficients, x, y):
    """Height in mm for normalized coordinates along the ellipse's two axes."""
    c = _coefficients(coefficients)
    return _weights(x, y)[..., :len(c)] @ c


def _crossings(poly, bound):
    """Isolate sign changes of a low-degree polynomial within ±bound."""
    # A nearly zero tilt introduces a very distant root in an unbounded
    # companion-matrix solve. Restrict the search to monotone pieces instead.
    while poly and not poly[-1]:
        poly.pop()
    if len(poly) < 2:
        return []
    if len(poly) == 2:
        x = -poly[0] / poly[1]
        return [x] if -bound < x < bound else []
    cuts = _crossings([i * p for i, p in enumerate(poly) if i], bound)
    poly.reverse()

    def value(x):
        y = 0.
        for p in poly:
            y = y * x + p
        return y

    roots = []
    a, fa = -bound, value(-bound)
    for b in cuts + [bound]:
        fb = value(b)
        if fb == 0.:
            roots.append(b)
        elif fa * fb < 0.:
            left, right = a, b
            for _ in range(40):
                mid = .5 * (left + right)
                if fa * value(mid) > 0.:
                    left = mid
                else:
                    right = mid
            roots.append(.5 * (left + right))
        a, fa = b, fb
    return roots


def height_bounds(coefficients):
    """Analytical extrema over the entire ellipse, not just mesh vertices."""
    c = _coefficients(coefficients)
    amplitude = float(np.hypot(*c[3:])) if len(c) == 5 else 0.
    if not np.any(c[:3]):
        return -amplitude, amplitude
    tilt = SLOPE_SCALE * amplitude
    points = [0., *SCALES]
    # At fixed r the angular extrema lie along ±(tu,tv). A signed radius on
    # this diameter covers both branches. Its derivative is piecewise polynomial.
    for i, high in enumerate(SCALES):
        low = SCALES[i + 1] if i + 1 < len(SCALES) else 0.
        k = _KNOTS[:i + 1]
        poly = np.array([1., -3., 3., -1.]) * (
            (c[:i + 1] / k) @ (1. / k[:, None]) ** np.arange(4))
        # -8r Σ c_i/k_i (1-r²/k_i)^3 + tilt (1-r²)^3 (1-9r²)
        derivative = np.empty(9)
        derivative[1::2] = -8 * poly
        derivative[::2] = tilt * np.array([1., -12., 30., -28., 9.])
        roots = _crossings(derivative.tolist(), high)
        points.extend(abs(root) for root in roots if low < abs(root) < high)
    r = np.asarray(points)
    basis = _basis(r*r)
    h = basis @ c[:3]
    span = tilt * r * basis[:, 0]
    return float((h - span).min()), float((h + span).max())


def plane_axes(normal):
    """Right-handed orthonormal U, V columns. Near -Y they are +X and +Z."""
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n):
        raise ValueError('平面法向无效。')
    n = n / np.linalg.norm(n)
    # Project the same reference axis under small perturbations of a CAD normal.
    u = np.eye(3)[0 if abs(n[0]) < .9 else 1]
    u -= np.dot(u, n) * n
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(n, u)))


def _edge_distance(uv, edges):
    """Distance from the origin to the closest trimmed edge, including holes."""
    a, b = uv[edges].transpose(1, 0, 2)
    d = b - a
    f = np.clip(-(a * d).sum(1) / (d * d).sum(1), 0., 1.)
    return float(np.linalg.norm(a + f[:, None] * d, axis=1).min())


def _frame(part, face_id):
    ids = part.get('face_ids')
    if (ids is None or not isinstance(face_id, (int, np.integer)) or
            isinstance(face_id, bool) or face_id < 0 or not np.any(np.asarray(ids) == face_id)):
        raise ValueError('请选择有 CAD 面号的平面。需要时请重新导入 STEP。')
    tri = part['mesh'][np.asarray(ids) == face_id].astype(float)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = cross.sum(axis=0)
    length = np.linalg.norm(normal)
    if not length or not np.all(cross @ normal > 0):
        raise ValueError('所选面退化或法线不一致，请选择完整平面。')
    normal /= length
    eps = max(1.e-6, np.abs(tri).max() * 5.e-7)
    # STEP trim vertices shared with blends can deviate by a few 10s of nm.
    if np.ptp(tri @ normal) > max(eps, 2.e-5):
        raise ValueError('所选 CAD 面不是平面，请选择平面后重试。')
    axes = np.column_stack((plane_axes(normal), normal))
    center = np.average(tri.mean(axis=1), weights=cross @ normal, axis=0)
    vertices, indices = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    indices = indices.reshape(-1, 3)
    edges = _border(indices, len(vertices))
    if not len(edges):
        raise ValueError('所选面没有可用外轮廓。')
    # Leave a seam guard at the precision of the float32 transport mesh.
    uv = (vertices - center) @ axes[:, :2]
    radius = _edge_distance(uv, edges) - 8 * eps
    # A concave or trimmed face can have its centroid outside or on a trim.
    # Fall back to the triangle with the largest incircle in either case.
    q = tri - center
    if radius <= eps or not np.any(np.all(np.cross(q, np.roll(q, -1, axis=1)) @ normal >= -eps**2, axis=1)):
        lengths = np.linalg.norm(np.roll(tri, 1, 1) - np.roll(tri, -1, 1), axis=2)
        j = np.argmax((cross @ normal) / lengths.sum(axis=1))
        center = np.average(tri[j], weights=lengths[j], axis=0)
        uv = (vertices - center) @ axes[:, :2]
        radius = _edge_distance(uv, edges) - 8 * eps
    if radius <= eps:
        raise ValueError('所选面过窄，无法构造可靠的变形区域。')
    info = dict(center=center, normal=normal, radius=radius, outline=uv[edges])
    return info, axes, vertices, indices, edges, eps


def describe(part, face_id):
    """Safe radius about an interior origin, with boundary segments in local UV."""
    return _frame(part, face_id)[0]


def _orient(a, b, p):
    d, q = b - a, p - a
    return d[..., 0] * q[..., 1] - d[..., 1] * q[..., 0]


def _validate_contour(contour, uv, edges, inside, eps):
    """Ensure a simple CCW loop is contained in the trimmed CAD domain."""
    from contour_io import normalize_contour
    from matplotlib.path import Path

    loop = np.array(normalize_contour(contour), dtype=float, copy=True)
    a, b = uv[edges].transpose(1, 0, 2)
    d = b - a
    # Preserve vertices shared with neighbouring CAD faces. Inserting a new
    # point into a trim edge would require splitting the adjacent face as well.
    for p in loop:
        dist = np.linalg.norm(a - p, axis=1)
        nearest = dist.argmin()
        if dist[nearest] <= eps:
            p[:] = a[nearest]
        elif inside(*p) < 0:
            raise ValueError('轮廓超出所选 CAD 面或落入孔洞。')
        else:
            t = np.clip(((p - a) * d).sum(1) / (d * d).sum(1), 0., 1.)
            if np.any(np.linalg.norm(a + d * t[:, None] - p, axis=1) < eps):
                raise ValueError('轮廓点落在 CAD 边上，请留出间隙或吸附到原边界顶点。')
    loop = np.asarray(normalize_contour(loop), dtype=float)
    path = Path(loop)
    # A complete hole or trimmed-out notch can lie between valid vertices.
    if path.contains_points(np.vstack([a, (a + b) / 2]), radius=-2 * eps).any():
        raise ValueError('轮廓跨越 CAD 边界或包围孔洞。')
    for p, q in zip(loop, np.roll(loop, -1, axis=0)):
        side = _orient(p, q, a)
        tol = eps * np.linalg.norm(q - p)
        end = _orient(p, q, b)
        if np.any((side * end < -tol**2)
                  & (_orient(a, b, p) * _orient(a, b, q) < 0)):
            raise ValueError('轮廓与 CAD 边界或孔洞相交。')
        # Midpoints between CAD vertices on a contour edge test for chords
        # across notches. Coincident edges may legitimately lie on the trim.
        splits = (a - p) @ (q - p) / np.dot(q - p, q - p)
        other = (b - p) @ (q - p) / np.dot(q - p, q - p)
        # A reversed shared edge puts the region on the missing side of the
        # trim. This also detects contours that trace a hole exactly.
        if np.any((abs(side) < tol) & (abs(end) < tol) & (splits > other)
                  & (np.minimum(1., splits) > np.maximum(0., other))):
            raise ValueError('轮廓位于 CAD 面外或孔洞内。')
        cuts = np.sort(np.r_[0., splits[(abs(side) < tol) & (splits > 0.) & (splits < 1.)], 1.])
        mid = p + (cuts[:-1] + cuts[1:])[:, None] * .5 * (q - p)
        for m in mid[inside(*mid.T) < 0]:
            t = np.clip(((m - a) * d).sum(1) / (d * d).sum(1), 0., 1.)
            if np.linalg.norm(a + d * t[:, None] - m, axis=1).min() > eps:
                raise ValueError('轮廓超出所选 CAD 面或跨越孔洞。')
    return loop


def check_contour(part, face_id, contour):
    """Validate local UV coordinates and snap shared CAD vertices for preview."""
    from matplotlib.tri import Triangulation
    info, axes, vertices, indices, edges, eps = _frame(part, face_id)
    uv = (vertices - info['center']) @ axes[:, :2]
    finder = Triangulation(*uv.T, triangles=indices).get_trifinder()
    return _validate_contour(contour, uv, edges, finder, eps)


def _region_overlap(tri, loop, eps, *, cutting=False):
    """Triangle projections meeting the polygon interior, including thin walls."""
    from matplotlib.path import Path

    path = Path(loop)
    # Vertices, side midpoints and centroids account for degenerate walls and
    # coincident outlines. A side wall on the zero-height seam is harmless.
    pts = np.concatenate([tri, (tri + np.roll(tri, 1, axis=1)) / 2,
                          tri.mean(1, keepdims=True)], axis=1)
    hit = path.contains_points(pts.reshape(-1, 2), radius=-2*eps).reshape(len(tri), 7).any(1)
    lo, hi = tri.min(1), tri.max(1)
    for p, q in zip(loop, np.roll(loop, -1, axis=0)):
        ids = np.flatnonzero(~hit & ((lo <= np.maximum(p, q) + eps) &
                                     (hi >= np.minimum(p, q) - eps)).all(1))
        if not len(ids):
            continue
        a, b = tri[ids], np.roll(tri[ids], -1, axis=1)
        d = _orient(a, b, p)
        side = _orient(p, q, a)
        crossed = ((side * np.roll(side, -1, axis=1) < 0) & (d * _orient(a, b, q) < 0)).any(1)
        # A triangle can surround the whole contour. During retriangulation also
        # include both sides of a shared edge if a contour vertex splits it.
        on_edge = np.abs(d) <= eps * np.linalg.norm(b-a, axis=2)
        between = ((p - a) * (p - b)).sum(2) < -eps**2
        if cutting:
            contains = (d > 0).all(1) | (on_edge & between).any(1)
        else:
            contains = (d > 0).all(1) | (d < 0).all(1)
            # A wall projected to a line can enter only through vertices,
            # with no strict edge intersection or sample in the polygon.
            contains |= (on_edge & between & (np.abs(side) > eps * np.linalg.norm(q - p))).any(1)
        hit[ids] = crossed | contains
    return hit


def _fill_polygon(xy, chain):
    # An open side of the cavity is closed by the recovered trim edge.
    while len(chain) >= 3:
        for i in range(len(chain)):
            ear = [chain[i - 2], chain[i - 1], chain[i]]
            a, b, c = xy[ear]
            if _orient(a, b, c) <= 0:
                continue
            rest = xy[[k for k in chain if k not in ear]]
            if np.any((_orient(a, b, rest) >= 0) & (_orient(b, c, rest) >= 0)
                      & (_orient(c, a, rest) >= 0)):
                continue
            yield ear
            chain.pop(i - 1)
            break
        else:
            raise ValueError('无法保留此平面的裁剪边界。')


def _recover_edges(xy, cells, edges):
    """Delaunay can bridge a notch or hole. Retriangulate only crossed cells."""
    # Boundary vertices precede the disk samples. Interior edges cannot be trim edges.
    pairs = cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    existing = set(map(tuple, np.sort(pairs[pairs.max(1) <= edges.max()], axis=1)))
    for a, b in np.sort(edges, axis=1):
        if (a, b) in existing:
            continue
        p, q = xy[a], xy[b]
        t = xy[cells]
        u = np.roll(t, -1, axis=1)
        side = _orient(p, q, t)
        crossing = (side * np.roll(side, -1, axis=1) < 0) & (_orient(t, u, p) * _orient(t, u, q) < 0)
        cut = crossing.any(axis=1)
        if not cut.any():
            continue
        rim = dict(_border(cells[cut], len(xy)))
        added = []
        for start, end in ((a, b), (b, a)):
            chain = [start]
            while chain[-1] != end:
                k = rim.pop(chain[-1], None)
                if k is None:
                    raise ValueError('无法恢复此平面的裁剪边界。')
                chain.append(k)
            added.extend(_fill_polygon(xy, chain))
        cells = np.vstack((cells[~cut], added))
    return cells


def _triangulate(domain, offset, transform, inverse, radius, resolution):
    """Preserve original boundary vertices, including holes. Reject lost trim edges."""
    from matplotlib.tri import Triangulation

    # Delaunay in stretched coordinates gives comparable sampling along both axes.
    uv = (domain._uv - offset) @ transform
    # Concentric rings add interior vertices even for a two-triangle STEP plate.
    rings = resolution // 2
    n = np.arange(1, rings + 1) * 6
    r = np.repeat(np.arange(1, rings + 1) / rings, n)
    angle = np.concatenate([np.arange(m) * (2 * np.pi / m) for m in n])
    disk = np.vstack([[0., 0.], np.column_stack((r * np.cos(angle), r * np.sin(angle)))])
    xy = np.vstack([uv, radius * disk])
    local = np.vstack([domain._uv, offset + radius * disk @ inverse])
    try:
        cells = Triangulation(*xy.T).triangles
        cells = _recover_edges(xy, cells, domain._edges)
        cells = cells[domain._inside(*local[cells].mean(1).T) >= 0]
    except (ValueError, RuntimeError) as exc:
        raise ValueError('无法保留此平面的裁剪边界，请换一个平面或减小半径。') from exc
    # The rest of the solid was checked once. The replacement must have exactly
    # the same directed boundary, including the orientation of every inner loop.
    rim = _border(cells, len(xy))
    codes = np.array([len(xy), 1])
    if not np.array_equal(np.sort(rim @ codes), np.sort(domain._edges @ codes)):
        raise ValueError('重划网格后 CAD 面边界未闭合，请换一个平面。')
    active = len(xy) - n[-1]
    moves = np.any((cells >= len(uv)) & (cells < active), axis=1)
    if np.any((cells.min(1) < len(uv)) & moves):
        raise ValueError('变形区太靠近平面边界，请减小半径。')
    xyz = np.vstack([domain._boundary, domain.info['center'] + local[len(uv):] @ domain.axes.T])
    weights = np.zeros((len(xyz), len(SCALES) + 2))
    weights[len(uv):active] = _weights(*disk[:-n[-1]].T)
    return xyz, weights, cells


def _region_seam(loop, border, rim, step, eps):
    """Sample each straight edge, reusing existing vertices along shared edges."""
    shared = set(map(tuple, np.sort(rim, axis=1)))
    points = list(border)
    seam = []
    for p, q in zip(loop, np.roll(loop, -1, axis=0)):
        d = q - p
        length = np.linalg.norm(d)
        f = (border - p) @ d / (length * length)
        on = np.flatnonzero((np.abs(_orient(p, q, border)) <= eps * length)
                            & (f >= -eps / length) & (f <= 1. + eps / length))
        knots = [(0., None), (1., None)]
        for j in on:
            t = f[j]
            if abs(t) * length <= eps:
                knots[0] = 0., j
            elif abs(1. - t) * length <= eps:
                knots[1] = 1., j
            else:
                knots.append((t, j))
        knots.sort()
        for (a, i), (b, j) in zip(knots, knots[1:]):
            if i is None:
                seam.append(len(points))
                points.append(p + a * d)
            else:
                seam.append(i)
            if i is not None and j is not None and tuple(sorted((i, j))) in shared:
                continue
            count = int(np.ceil(length * (b - a) / step))
            for k in range(1, count):
                seam.append(len(points))
                points.append(p + (a + (b - a) * k / count) * d)
    return np.asarray(points), np.column_stack((seam, np.roll(seam, -1)))


def _region_mesh(domain, contour, resolution):
    """Retriangulate only the intersected part of the original CAD face."""
    from matplotlib.path import Path
    from matplotlib.tri import Triangulation

    uv, index = domain._face_uv, domain._face_cells
    affected = _region_overlap(uv[index], contour, domain._eps, cutting=True)
    edges = _border(index[affected], len(uv))
    border = np.unique(edges)
    if not len(border):
        raise ValueError('轮廓未覆盖有效的平面区域。')
    rim = np.searchsorted(border, edges)
    span = np.ptp(contour, axis=0)
    step = span.max() / resolution
    if span.min() < 32 * domain._eps or step < 2 * domain._eps:
        raise ValueError('轮廓尺寸过小，无法生成可靠的曲面网格。')
    fixed, seam = _region_seam(contour, uv[border], rim, step, domain._eps)
    axes = [np.linspace(a, a + w, max(8, int(np.ceil(w / step))) + 1)
            for a, w in zip(contour.min(0), span)]
    samples = np.column_stack([a.ravel() for a in np.meshgrid(*axes)])
    path = Path(contour)
    margin = .2 * min(step, span.min() / 8)
    samples = samples[path.contains_points(samples) & path.contains_points(samples, radius=-margin)]
    if not len(samples):
        raise ValueError('轮廓过窄，无法在内部布置曲面采样点。')
    xy = np.vstack([fixed, samples])
    try:
        cells = Triangulation(*xy.T).triangles
        cells = _recover_edges(xy, cells, np.vstack([rim, seam]))
        owners = domain._inside(*xy[cells].mean(1).T)
        cells = cells[(owners >= 0) & affected[owners]]
    except (ValueError, RuntimeError) as exc:
        raise ValueError('无法保留轮廓的裁剪边，请调整轮廓或减小区域。') from exc
    # Both oriented boundaries must match. No exterior cell may use a vertex
    # with nonzero displacement, even at the concave corners of the region.
    interior = path.contains_points(xy[cells].mean(1))
    codes = np.array([len(xy), 1])
    for triangles, required in ((cells, rim), (cells[interior], seam)):
        actual = _border(triangles, len(xy))
        if not np.array_equal(np.sort(actual @ codes), np.sort(required @ codes)):
            raise ValueError('自定义轮廓未与平面完整接合，请调整边界。')
    if np.any(cells[~interior] >= len(fixed)):
        raise ValueError('轮廓边界附近存在跨界三角片。')
    xyz = domain.info['center'] + xy @ domain.axes.T
    xyz[:len(border)] = domain._face_xyz[border]
    return xyz, cells, samples, domain._face_xyz[index[~affected]]


def _separation(z, eps):
    lo, hi = z.min(1), z.max(1)
    out = lo[hi >= -eps].min(initial=np.inf)
    inward = -hi[lo <= eps].max(initial=-np.inf)
    return max(0., out), max(0., inward)


def _clearances(projected, offset, transform, extent, radius, eps):
    """Conservative axial separation from triangles projecting into the ellipse."""
    triangles, lo, hi = projected
    t = triangles[np.all((lo <= offset + extent) & (hi >= offset - extent), axis=1)]
    a = (t[:, :, :2] - offset) @ transform
    d = np.roll(a, -1, 1) - a
    f = np.clip(-(a * d).sum(2) / np.maximum((d * d).sum(2), 1.e-30), 0., 1.)
    near = np.any(((a + f[:, :, None] * d) ** 2).sum(2) <= radius**2, axis=1)
    cross = a[:, :, 0] * d[:, :, 1] - a[:, :, 1] * d[:, :, 0]
    covered = (cross.min(1) > 0) | (cross.max(1) < 0)
    return _separation(t[near | covered, :, 2], eps)


def _moments(tri, center):
    a, b, c = (tri - center).transpose(1, 0, 2)
    dv = (a * np.cross(b, c)).sum(1) / 6.
    return dv.sum(), dv @ (a + b + c) / 4.


class PlaneDomain:
    """Cache fixed mesh, projections and topology for a search on one CAD plane."""

    def __init__(self, parts, part_index, face_id):
        from matplotlib.tri import Triangulation
        if not isinstance(part_index, (int, np.integer)) or not 0 <= part_index < len(parts):
            raise ValueError('请选择有效零件。')
        self._parts, self._index, self._face = parts, part_index, face_id
        part = parts[part_index]
        self.info, axes, vertices, indices, edges, self._eps = _frame(part, face_id)
        self.axes = axes[:, :2]
        uv = (vertices - self.info['center']) @ self.axes
        try:
            self._inside = Triangulation(*uv.T, triangles=indices).get_trifinder()
        except (ValueError, RuntimeError) as exc:
            raise ValueError('无法确认平面裁剪轮廓，请换一个平面。') from exc
        border = np.unique(edges)
        self._edges = np.searchsorted(border, edges)
        self._boundary, self._uv = vertices[border], uv[border]
        self._face_xyz, self._face_uv, self._face_cells = vertices, uv, indices
        self._region_key = self._region = None
        closed, repaired, _ = _closed_mesh(part['mesh'].astype(np.float32))
        if repaired or len(closed) != len(part['mesh']):
            raise ValueError('原零件网格有缺口或退化三角片。')
        keep = part['face_ids'] != face_id
        self._other, self._ids = part['mesh'][keep], part['face_ids'][keep]
        self._volume, self._moment = _moments(self._other, self.info['center'])
        self._projections = []
        for i, p in enumerate(parts):
            mesh = self._other if i == part_index else p['mesh']
            t = (mesh - self.info['center']) @ axes
            self._projections.append((t, t[:, :, :2].min(1), t[:, :, :2].max(1)))

    def patch(self, radius, resolution=48, *, offset=(0., 0.), aspect=1., angle=0.):
        return Patch(self._parts, self._index, self._face, radius, resolution,
                     offset=offset, aspect=aspect, angle=angle, _domain=self)

    def region_patch(self, contour, resolution=48, *, offset=(0., 0.), aspect=1., angle=0.):
        """Keep the trim and safety checks fixed while moving the height field."""
        if not isinstance(resolution, (int, np.integer)) or not 8 <= resolution <= 512:
            raise ValueError('网格分辨率应为 8 至 512 之间的整数。')
        points = np.asarray(contour, dtype=float)
        key = resolution, points.shape, points.tobytes()
        if key != self._region_key:
            loop = _validate_contour(points, self._uv, self._edges, self._inside, self._eps)
            self._region = _RegionPatch(self, loop, resolution)
            self._region_key = key
        return self._region.position(offset, aspect, angle)


class Patch:
    """Radius is the semimajor axis. Angle is in degrees from U towards V."""

    def __init__(self, parts, part_index, face_id, radius, resolution=48, *,
                 offset=(0., 0.), aspect=1., angle=0., _domain=None):
        if not isinstance(resolution, (int, np.integer)) or not 8 <= resolution <= 512:
            raise ValueError('网格分辨率应为 8 至 512 之间的整数。')
        offset = np.asarray(offset, dtype=float)
        if (offset.shape != (2,) or not np.isfinite(offset).all() or not 0 < aspect <= 1
                or not np.isfinite([angle, radius]).all()):
            raise ValueError('请检查面内偏移、角度和短长轴比。')
        domain = _domain if _domain is not None else PlaneDomain(parts, part_index, face_id)
        eps = domain._eps
        if radius * aspect <= 32 * eps or domain._inside(*offset) < 0:
            raise ValueError('变形区域过小或中心超出 CAD 面。')
        rad = np.deg2rad(angle % 360.)
        c, s = np.cos(rad), np.sin(rad)
        transform = np.array([[c, -s / aspect], [s, c / aspect]])
        inverse = np.array([[c, s], [-s * aspect, c * aspect]])
        # Map the full ellipse to a disk before checking exact segment distances.
        # Checking sampled points on the ellipse could miss a notch or hole.
        maximum = _edge_distance((domain._uv - offset) @ transform, domain._edges) - 8 * eps / aspect
        if radius > maximum:
            raise ValueError(f'变形区超出面边界，当前位置最大可用半长轴为 {max(0., maximum):.6g} mm。')
        self._parts, self._index = parts, part_index
        self._origin = domain.info['center']
        self.center = self._origin + domain.axes @ offset
        self.normal, self.radius = domain.info['normal'], radius
        self.offset, self.aspect, self.angle = offset.copy(), aspect, angle
        self._volume, self._moment, self._other = domain._volume, domain._moment, domain._other
        self._eps = eps
        self._wall = np.inf
        self._out = self._in = np.inf
        extent = radius * np.linalg.norm(inverse, axis=0) + eps
        for i, projected in enumerate(domain._projections):
            out, inward = _clearances(projected, offset, transform, extent, radius + eps / aspect, eps)
            if i == part_index:
                self._wall = inward
            self._out = min(self._out, max(0., out - eps))
            self._in = min(self._in, max(0., inward - eps))
        self._xyz, self._weights, self._cells = _triangulate(
            domain, offset, transform, inverse, radius, resolution)
        self._ids = np.r_[domain._ids, np.full(len(self._cells), face_id, np.int32)]

    def limits(self, max_out, max_in, min_wall):
        """Both returned bounds are unsigned distances in mm."""
        if not np.isfinite([max_out, max_in, min_wall]).all() or min(max_out, max_in, min_wall) < 0:
            raise ValueError('变形限制和最小壁厚必须为非负的有限数值。')
        # Float32 vertices of a nominally 1 mm shell can project to 0.9999997 mm.
        # A tolerance-sized deficit only permits adding material, never thinning.
        if self._wall + self._eps < min_wall:
            raise ValueError('无法确认整个变形区域都满足最小壁厚，请缩小变形区域或检查原始壁厚。')
        remaining = max(0., self._wall - min_wall - self._eps)
        return min(max_out, self._out), min(max_in, self._in, remaining)

    def deform(self, coefficients):
        low, high = height_bounds(coefficients)
        if high > self._out or -low > self._in:
            raise ValueError('曲面可能穿透其他面或零件，请减小变形量。')
        xyz = self._xyz + np.outer(self._weights[:, :len(coefficients)] @ coefficients, self.normal)
        tri = xyz[self._cells].astype(np.float32)
        a, b, c = tri.astype(float).transpose(1, 0, 2)
        if not np.all(np.cross(b - a, c - a) @ self.normal > 0):
            raise ValueError('曲面网格退化，请检查模型尺寸或减小变形量。')
        dv, moment = _moments(tri, self._origin)
        volume = float(self._volume + dv)
        if volume <= 0:
            raise ValueError('变形后实体体积无效。')
        mesh = np.vstack([self._other, tri])
        parts = list(self._parts)
        parts[self._index] = dict(parts[self._index], mesh=mesh, face_ids=self._ids,
                                  volume=volume, mesh_volume=volume,
                                  centroid=self._origin + (self._moment + moment) / volume,
                                  bbox=np.array([mesh.min((0, 1)), mesh.max((0, 1))]))
        return parts


class _RegionPatch(Patch):
    """One cached mesh template per custom contour and sampling resolution."""

    def __init__(self, domain, contour, resolution):
        from optimize_region import region_frame, region_window

        self._parts, self._index = domain._parts, domain._index
        self._origin, self.normal = domain.info['center'], domain.info['normal']
        self._axes, self._eps = domain.axes, domain._eps
        self.contour = contour
        self._center_uv, self.radius, _ = region_frame(contour)
        self._xyz, self._cells, self._samples, unchanged = _region_mesh(domain, contour, resolution)
        self._window = region_window(contour, self._samples)
        self._other = np.vstack([domain._other, unchanged.astype(np.float32)])
        self._ids = np.r_[domain._ids, np.full(len(unchanged) + len(self._cells), domain._face, np.int32)]
        self._volume, self._moment = _moments(self._other, self._origin)
        self._wall = self._out = self._in = np.inf
        lower, upper = contour.min(0) - self._eps, contour.max(0) + self._eps
        for i, (proj, lo, hi) in enumerate(domain._projections):
            tri = proj[np.all((lo <= upper) & (hi >= lower), axis=1)]
            if not len(tri):
                continue
            overlap = _region_overlap(tri[:, :, :2], contour, self._eps)
            out, inward = _separation(tri[overlap, :, 2], self._eps)
            if i == self._index:
                self._wall = inward
            self._out = min(self._out, max(0., out - self._eps))
            self._in = min(self._in, max(0., inward - self._eps))

    def position(self, offset, aspect, angle):
        from optimize_region import region_weights

        offset = np.asarray(offset, dtype=float)
        if (offset.shape != (2,) or not np.isfinite(offset).all()
                or not 0 < aspect <= 1 or not np.isfinite(angle)):
            raise ValueError('请检查面内偏移、角度和短长轴比。')
        patch = copy(self)
        patch.center = self._origin + self._axes @ (self._center_uv + offset)
        patch.offset, patch.aspect, patch.angle = offset.copy(), aspect, angle
        patch._weights = np.zeros((len(self._xyz), 5))
        patch._weights[-len(self._samples):] = region_weights(
            self.contour, self._samples, offset, aspect, angle, window=self._window)
        return patch
