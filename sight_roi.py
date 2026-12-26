"""Geometric line-of-sight filtering for a CAD evaluation face, independent of transport."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _occlude(mask, triangles, x, y, distance):
    # Vertices are relative to the source in (screen U, screen V, forward depth).
    # If [a b c] q = (x,y,distance), q/sum(q) are barycentric coordinates
    # and the fraction of the segment at the intersection is 1/sum(q).
    n = len(x)
    for t in triangles:
        a, b, c = t
        near, far = min(a[2], b[2], c[2]), max(a[2], b[2], c[2])
        if near > distance + 1.e-8 or far <= 0.:
            continue
        x0 = y0 = 0
        x1 = y1 = n
        if near > 1.e-12:
            ua, ub, uc = a[0]*distance/a[2], b[0]*distance/b[2], c[0]*distance/c[2]
            va, vb, vc = a[1]*distance/a[2], b[1]*distance/b[2], c[1]*distance/c[2]
            x0 = np.searchsorted(x, min(ua, ub, uc) - 1.e-8)
            x1 = np.searchsorted(x, max(ua, ub, uc) + 1.e-8, side='right')
            y0 = np.searchsorted(y, min(va, vb, vc) - 1.e-8)
            y1 = np.searchsorted(y, max(va, vb, vc) + 1.e-8, side='right')
            if x0 >= x1 or y0 >= y1:
                continue
        u, v, w = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        det = a[0]*u[0] + a[1]*u[1] + a[2]*u[2]
        if abs(det) < 1.e-17:
            continue
        u /= det
        v /= det
        w /= det
        for j in range(y0, y1):
            cu = u[1]*y[j] + u[2]*distance
            cv = v[1]*y[j] + v[2]*distance
            cw = w[1]*y[j] + w[2]*distance
            for i in range(x0, x1):
                if not mask[j, i]:
                    continue
                p = x[i]*u[0] + cu
                if p < -1.e-8:
                    continue
                q = x[i]*v[0] + cv
                if q < -1.e-8:
                    continue
                r = x[i]*w[0] + cw
                if r >= -1.e-8 and p+q+r >= 1. - 1.e-9:
                    mask[j, i] = False


def exclude_blocked(cfg, parts, mask, xy, basis, face_depth):
    """Restrict the statistical mask only. The actual ray budget and paths do not change."""
    spec = cfg['roi_face']['sight']
    if spec.get('axis') != cfg['axis']:
        raise ValueError('无遮挡参考面与接收轴不一致，请重新设置参考面')
    if not cfg.get('enabled', True) or any(s.get('enabled', True) and any(s.get('mcd', [1]))
                                           for s in cfg.get('extra_sources', ())):
        raise ValueError('无遮挡评价仅支持点亮首灯，请关闭其他光源')
    normal, u, v = basis
    origin = np.asarray(cfg['source'], dtype=float)
    offset = np.asarray(cfg['detector']) - origin
    plane = float(spec['plane']) * normal.sum()
    distance = float(plane - origin @ normal)
    if not np.isfinite(distance) or distance <= 0 or plane > face_depth + 1.e-7:
        raise ValueError('无遮挡参考面须位于光源中心与评价面之间，可与评价面重合')
    x, y = xy + offset @ u, xy + offset @ v
    transform = np.stack((u, v, normal), axis=1)
    for idx, material in enumerate(cfg['materials']):
        if material['kind'] != 'opaque' or idx == cfg['roi_face']['part']:
            continue
        tri = np.asarray(parts[idx]['mesh'], dtype=float)
        _occlude(mask, np.ascontiguousarray((tri-origin) @ transform), x, y, distance)
    if not mask.any():
        raise ValueError('参考面在评价区域内被完全遮挡，请核对光源和参考面位置')
