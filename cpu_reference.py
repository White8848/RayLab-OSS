"""Independent CPU reference for the optical ray tracer.

Distances are in mm. Histograms and the four energy counters accumulate
weights, not lumens. Only the display polylines are stored in float32.
"""
import math

import numpy as np
from numba import njit, prange

from portable_trace import check_cancelled


@njit(inline="always")
def _draw(state):
    # Keep an int64 carrier with the low 32 bits of the PCG state.
    state = (state * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return state, (((word >> 22) ^ word) + 0.5) / 4294967296.0


@njit(cache=True)
def _closest(triangles, x, y, z, dx, dy, dz):
    """Double-sided Möller–Trumbore against every triangle, without a BVH."""
    nearest, index = math.inf, -1
    for j in range(len(triangles)):
        ax, ay, az = triangles[j, 3], triangles[j, 4], triangles[j, 5]
        bx, by, bz = triangles[j, 6], triangles[j, 7], triangles[j, 8]
        px, py, pz = dy * bz - dz * by, dz * bx - dx * bz, dx * by - dy * bx
        det = ax * px + ay * py + az * pz
        if abs(det) < 1e-14:
            continue
        sx, sy, sz = x - triangles[j, 0], y - triangles[j, 1], z - triangles[j, 2]
        u = (sx * px + sy * py + sz * pz) / det
        if not 0.0 <= u <= 1.0:
            continue
        qx, qy, qz = sy * az - sz * ay, sz * ax - sx * az, sx * ay - sy * ax
        v = (dx * qx + dy * qy + dz * qz) / det
        if v < 0.0 or u + v > 1.0:
            continue
        t = (bx * qx + by * qy + bz * qz) / det
        if 1e-4 <= t < nearest:
            index, nearest = j, t
    return index, nearest


@njit(cache=True, parallel=True, nogil=True)
def _trace(triangles, rays, seed, radius, sin2max, height, width, limit,
           glass, reflectivity, ior, absorption, grids, paths, totals, offset, chunk):
    blocks, pixels = grids.shape[:2]
    half = width * 0.5
    clip = 2.0 * max(width, height)
    for block in prange(blocks):
        start = np.int64(block) * rays // blocks + offset
        stop = min(start + chunk, (np.int64(block) + 1) * rays // blocks)
        captured, escaped = totals[block, 0], totals[block, 1]
        absorbed, truncated = totals[block, 2], totals[block, 3]
        for i in range(start, stop):
            state = (i ^ seed) & 0xFFFFFFFF
            state, v = _draw(state)
            rad = radius * math.sqrt(v)
            state, v = _draw(state)
            phi = 2 * math.pi * v
            x, y, z = rad * math.cos(phi), rad * math.sin(phi), 0.0
            state, v = _draw(state)
            sin2 = v * sin2max
            state, v = _draw(state)
            phi = 2 * math.pi * v
            dx = math.sqrt(sin2) * math.cos(phi)
            dy = math.sqrt(sin2) * math.sin(phi)
            dz = math.sqrt(1.0 - sin2)
            draw = i < len(paths)
            if draw:
                paths[i, 0, 0], paths[i, 0, 1], paths[i, 0, 2] = x, y, z
            inside = False
            weight = 1.0
            for depth in range(limit + 1):
                j, t = _closest(triangles, x, y, z, dx, dy, dz)
                if j < 0:
                    t = (height - z) / dz if dz > 0.0 else (-z / dz if dz < 0.0 else clip)
                    hx, hy = x + dx * t, y + dy * t
                    if inside:
                        # A boundary missed at a grazing angle is unresolved, not transmitted.
                        truncated += weight
                        t = min(t, clip)
                    elif dz > 0.0 and -half <= hx <= half and -half <= hy <= half:
                        ix = min(pixels - 1, int((hx + half) * pixels / width))
                        iy = min(pixels - 1, int((hy + half) * pixels / width))
                        grids[block, iy, ix] += weight
                        captured += weight
                    else:
                        escaped += weight
                        t = min(t, clip)
                    if draw:
                        paths[i, depth + 1, 0] = x + t * dx
                        paths[i, depth + 1, 1] = y + t * dy
                        paths[i, depth + 1, 2] = z + t * dz
                    break

                x, y, z = x + dx * t, y + dy * t, z + dz * t
                if draw:
                    paths[i, depth + 1, 0], paths[i, depth + 1, 1], paths[i, depth + 1, 2] = x, y, z
                if inside:
                    after = weight * math.exp(-absorption * t)
                    absorbed += weight - after
                    weight = after
                if depth == limit:
                    truncated += weight
                    break

                nx, ny, nz = triangles[j, 9], triangles[j, 10], triangles[j, 11]
                ci = -(dx * nx + dy * ny + dz * nz)
                if ci < 0.0:
                    nx, ny, nz, ci = -nx, -ny, -nz, -ci
                ci = min(1.0, ci)
                # d' = a*d + b*n. Start with reflection and replace on transmission.
                a, b = 1.0, 2.0 * ci
                if glass:
                    state, v = _draw(state)  # one draw even for total internal reflection
                    eta = ior if inside else 1.0 / ior
                    st2 = eta * eta * (1.0 - ci * ci)
                    if st2 < 1.0:
                        ct = math.sqrt(1.0 - st2)
                        rs = (eta * ci - ct) / (eta * ci + ct)
                        rp = (ci - eta * ct) / (ci + eta * ct)
                        if v >= 0.5 * (rs * rs + rp * rp):
                            a, b = eta, eta * ci - ct
                            inside = not inside
                else:
                    after = weight * reflectivity
                    absorbed += weight - after
                    weight = after
                if weight == 0.0:
                    break
                dx, dy, dz = a * dx + b * nx, a * dy + b * ny, a * dz + b * nz
                inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
                dx, dy, dz = dx * inv, dy * inv, dz * inv
        totals[block, 0], totals[block, 1] = captured, escaped
        totals[block, 2], totals[block, 3] = absorbed, truncated


def run(cfg, mesh, *, cancelled=None):
    """Return (y,x) weights, sample paths and captured/escaped/absorbed/truncated."""
    check_cancelled(cancelled)
    rays = int(cfg['rays'])
    pixels = int(cfg['pixels'])
    limit = int(cfg['max_bounces'])
    mesh = np.asarray(mesh)
    if mesh.ndim != 3 or mesh.shape[1:] != (3, 3):
        raise ValueError('mesh 应为 (M, 3, 3) 三角形数组')
    if rays < 1 or not 1 <= pixels <= 4096 or not 0 <= limit <= 4096:
        raise ValueError('CPU 校验要求光线数为正、像素数为 1–4096、反弹次数为 0–4096')
    if rays > 50_000_000 or rays * len(mesh) > 2_000_000_000 or len(mesh) > 1_000_000:
        raise ValueError('CPU 逐三角形校验工作量过大，请减少光线数或三角面数。')

    tri = mesh.astype(np.float64, copy=False)
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    normal = np.cross(a, b)
    norm = np.linalg.norm(normal, axis=1)
    normal /= np.where(norm == 0.0, 1.0, norm)[:, None]
    triangles = np.column_stack((tri[:, 0], a, b, normal))
    # Each block owns its bins. Fixed reduction order, no atomics or per-ray buffers.
    blocks = max(1, min(16, rays, (64 << 20) // (8 * pixels * pixels)))
    grids = np.zeros((blocks, pixels, pixels), np.float64)
    totals = np.zeros((blocks, 4), np.float64)
    paths = np.full((min(128, rays), limit + 2, 3), np.nan, np.float32)
    seed = (int(cfg['seed']) * 0x9E3779B9) & 0xFFFFFFFF
    # Advance every block through its original interval, retaining its private
    # counters and addition order. Return to Python regularly for interactive runs.
    longest = (rays + blocks - 1) // blocks
    chunk = longest
    if cancelled is not None:
        chunk = max(1, min(65_536, 4_194_304 // max(1, len(mesh))) // blocks)
    for offset in range(0, longest, chunk):
        check_cancelled(cancelled)
        _trace(triangles, rays, seed, float(cfg['source_radius']),
               math.sin(math.radians(cfg['angle'])) ** 2, float(cfg['height']),
               float(cfg['width']), limit, cfg['mode'] == 'glass', float(cfg['reflectivity']),
               float(cfg['ior']), float(cfg['absorption']), grids, paths, totals, offset, chunk)
    check_cancelled(cancelled)
    for j in range(1, blocks):
        grids[0] += grids[j]
    counts = grids[0] if blocks == 1 else grids[0].copy()
    return counts, paths, totals.sum(axis=0)
