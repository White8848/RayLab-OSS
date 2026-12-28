"""Area-preserving receiver cells on the actual, triangulated optical surface."""
import math

import numpy as np
from numba import njit


def facets(part, face, ids, pixels):
    # The tracer intersects float32 vertices. Measure that same geometry in double precision.
    vertices = np.asarray(part['mesh'])[ids].astype(np.float32, copy=False).astype(np.float64)
    a, b, c = vertices.transpose(1, 0, 2)
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    valid = area > 0
    size = int(valid.sum())
    name = f"零件 {face['part']} · 面 {face['id']}"
    if not size or not np.isfinite(area).all():
        raise ValueError(f'{name} 没有有效的接收面积。')
    if size > pixels**2:
        required = math.ceil(math.sqrt(size))
        hint = f'请将每边像素数提高到至少 {required}。' if required <= 2048 else '请降低导入网格的密度。'
        raise ValueError(f'{name} 有 {size:,} 个有效三角形，超过该面的 {pixels**2:,} 个采样单元。{hint}')
    return ids[valid].astype(np.int32), vertices[valid], area[valid]


def _allocate(area, budget):
    """Give every triangle one or more cells, approximating equal cell area."""
    # Fix undersized facets at one cell, then apportion the remaining cells by area.
    order = np.argsort(area, kind='stable')
    sorted_area = area[order]
    remaining = np.cumsum(sorted_area[::-1])[::-1]
    small = int(np.argmax(sorted_area * (budget - np.arange(len(area))) >= remaining))
    counts = np.ones(len(area), np.int32)
    active = order[small:]
    target = area[active] * ((budget - small) / remaining[small])
    counts[active] = np.maximum(1, np.floor(target)).astype(np.int32)
    extra = budget - int(counts.sum())
    if extra:
        priority = np.argsort(counts[active] - target, kind='stable')
        counts[active[priority[:extra]]] += 1
    return counts


@njit(cache=True, nogil=True)
def _subdivide(vertices, counts, cuts, centers):
    """Preorder binary tree. Each cut separates left/m of the area, along a longest edge.

    A subtree of m cells uses exactly m-1 branch records. The hit kernels need only
    one byte per branch and barycentric coordinates. Export can replay the tree to
    obtain physical cell centers without keeping a second tessellation in memory.
    """
    # Depth <= 22 at the maximum resolution (2048 squared).
    stack = np.empty((24, 3, 3), np.float64)
    sizes = np.empty(24, np.int32)
    node = 0
    cell = 0
    export = len(centers) > 0
    for i in range(len(counts)):
        for v in range(3):
            for d in range(3):
                stack[0, v, d] = vertices[i, v, d]
        sizes[0] = counts[i]
        top = 0
        while top >= 0:
            m = sizes[top]
            if m == 1:
                if export:
                    for d in range(3):
                        centers[cell, d] = (stack[top, 0, d] + stack[top, 1, d] + stack[top, 2, d]) / 3.
                cell += 1
                top -= 1
                continue
            if export:
                a = int(cuts[node])
            else:
                a, longest = 0, -1.
                for v in range(3):
                    length = 0.
                    for d in range(3):
                        diff = stack[top, v, d] - stack[top, (v+1) % 3, d]
                        length += diff * diff
                    if length > longest:
                        a, longest = v, length
                cuts[node] = a
            node += 1
            b = (a + 1) % 3
            left = m // 2
            sizes[top] = m - left
            sizes[top+1] = left
            # Retain the right child on the stack and descend left first.
            for d in range(3):
                for v in range(3):
                    stack[top+1, v, d] = stack[top, v, d]
                mid = stack[top, a, d] + (stack[top, b, d] - stack[top, a, d]) * (left / m)
                stack[top, a, d] = mid
                stack[top+1, b, d] = mid
            top += 1


def layout(part, face, ids, pixels):
    triangles, vertices, area = facets(part, face, ids, pixels)
    counts = _allocate(area, pixels**2)
    starts = np.cumsum(counts, dtype=np.int32) - counts
    cuts = np.empty(pixels**2 - len(counts), np.uint8)
    _subdivide(vertices, counts, cuts, np.empty((0, 3), np.float64))
    return dict(triangles=triangles, starts=starts, counts=counts, cuts=cuts,
                cell_mm2=area / counts)


def cell_areas(surface):
    return np.repeat(surface['cell_mm2'], surface['counts'])


def centers_mm(surface, part):
    vertices = np.asarray(part['mesh'])[surface['triangles']].astype(np.float32, copy=False).astype(np.float64)
    centers = np.empty((int(surface['counts'].sum()), 3), float)
    _subdivide(vertices, surface['counts'], surface['cuts'], centers)
    return centers


def metrics(lux, area):
    """Area-weighted statistics on the whole face. No screen-space aperture or padding."""
    flux = float(np.dot(lux, area))
    total = float(area.sum())
    mean = flux / total
    order = np.argsort(lux, kind='stable')
    cumulative = np.cumsum(area[order])
    p10, p90 = lux[order[np.searchsorted(cumulative, cumulative[-1] * np.array([.1, .9]))]]
    cv = math.sqrt(float(np.dot((lux - mean)**2, area)) / total) / mean if mean else 0.
    return dict(mean=mean, peak=float(lux.max()), p10=float(p10), p90=float(p90),
                uniformity=float(p10 / p90) if p90 else 0., uniformity_valid=bool(p90 > 0),
                nonzero_tiles=int(np.count_nonzero(lux)), cv=cv, tiles=int(len(lux)))
