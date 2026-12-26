"""A compact C³ height field on a user-drawn, possibly concave planar region."""
import numpy as np
from matplotlib.path import Path

from optimize_mesh import _weights


def region_frame(contour):
    """Return the UV origin, characteristic radius and edge transition width in mm."""
    p = np.asarray(contour, dtype=float)
    span = np.ptp(p, axis=0)
    return p.min(axis=0) + span / 2, float(np.linalg.norm(span) / 2), float(.18 * span.min())


def region_window(contour, uv):
    """Smoothly join the surrounding plane along every segment, including notches.

    A minimum over distances would introduce ridges on the medial axis. Instead
    multiply smooth, compact segment factors. The tangential overrun uses a
    fourth-order positive part at each endpoint. The normal factor vanishes as
    distance^4 along an edge. This makes extension by zero C³ at corners too.
    """
    polygon = np.asarray(contour, dtype=float)
    points = np.asarray(uv, dtype=float)
    _, _, width = region_frame(polygon)
    window = Path(polygon).contains_points(points).astype(float)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        # Distances beyond the transition band cannot affect the product.
        nearby = ((points >= np.minimum(a, b) - 2 * width) &
                  (points <= np.maximum(a, b) + 2 * width)).all(axis=1)
        if not nearby.any():
            continue
        direction = b - a
        length = np.linalg.norm(direction)
        along = direction / length
        q = (points[nearby] - a) / width
        t = q @ along
        d = q[:, 0] * along[1] - q[:, 1] * along[0]
        over = np.maximum.reduce([-t, t - length / width, np.zeros_like(t)])
        squared = d*d + over**4 / (over*over + .01)
        # For squared >= 1 this is exactly one with three flat derivatives.
        window[nearby] *= (1. - np.maximum(0., 1. - squared)**4)**2
    return window


def region_weights(contour, uv, offset=(0., 0.), aspect=1., angle=0., *, window=None):
    """Shape controls move the field, never the user-defined support boundary."""
    uv = np.asarray(uv, dtype=float)
    origin, radius, _ = region_frame(contour)
    if window is None:
        window = region_window(contour, uv)
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    x, y = ((uv - origin - offset) @ np.array([[c, -s], [s, c]]) / radius).T
    y = y / aspect
    # Map the entire plane smoothly into the open unit disk. No circular
    # cutoff can erase a distant arm of a concave or elongated polygon.
    scale = np.sqrt(1. + x*x + y*y)
    return window[:, None] * _weights(x / scale, y / scale)


def region_profile(contour, shape, coefficients, minor=False):
    """Sample through the design center, using the same field as the mesh."""
    origin, radius, _ = region_frame(contour)
    center = origin + shape['offset']
    a = np.deg2rad(shape['angle'] + (90 if minor else 0))
    direction = np.array([np.cos(a), np.sin(a)])
    extent = max(radius, float(np.max(np.abs((np.asarray(contour) - center) @ direction))))
    r = np.linspace(-extent, extent, 601)
    weights = region_weights(contour, center + r[:, None] * direction, **shape)
    return r, weights[:, :len(coefficients)] @ coefficients
