"""Plane-focused finite-aperture photometer. Distances and diameters are in mm."""

import math
import numpy as np

DEFAULT = dict(enabled=False, distance=60.0, diameter=16.0, u=0.0, v=0.0, focal=16.0)


def camera(cfg):
    data = cfg.get('camera', {})
    if not isinstance(data, dict):
        raise ValueError('相机参数格式错误')
    c = {**DEFAULT, **data}
    if type(c['enabled']) is not bool:
        raise ValueError('相机开关须为布尔值')
    for k in ('distance', 'diameter', 'u', 'v', 'focal'):
        if type(c[k]) not in (int, float) or not math.isfinite(c[k]) or abs(c[k]) > 1e7:
            raise ValueError('相机参数超出范围')
    if not 0.001 <= c['focal'] < c['distance'] or c['diameter'] < 0.001:
        raise ValueError('相机需要正的入瞳直径和焦距，物距须大于焦距')
    return c


def measurement_name(cfg):
    c = camera(cfg)
    if not c['enabled']:
        return f"观察半角 {cfg['angle']:g}°"
    return f"相机  D {c['distance']:g} mm  /  Ø {c['diameter']:g} mm"


def projected_angle(cfg):
    """Integral of cos(theta) dOmega over a parallel circular pupil for each pixel.
    Stable rationalized form for a small pupil, midpoint quadrature over pixels.
    """
    c = camera(cfg)
    if not c['enabled']:
        return math.pi * math.sin(math.radians(cfg['angle'])) ** 2
    d2, a2 = c['distance'] ** 2, (0.5 * c['diameter']) ** 2
    pos = ((np.arange(cfg['pixels']) + 0.5) / cfg['pixels'] - 0.5) * cfg['width']
    b = d2 - a2 + (pos[None, :] - c['u']) ** 2 + (pos[:, None] - c['v']) ** 2
    disc = np.sqrt(b * b + 4 * d2 * a2)
    # Avoid cancellation when the point is beneath the pupil.
    return np.where(
        b >= 0, 2 * math.pi * d2 * a2 / (disc * (disc + np.maximum(b, 0.0))), 0.5 * math.pi * (1 - b / disc)
    )


def sensor(cfg):
    c = camera(cfg)
    magnification = c['focal'] / (c['distance'] - c['focal'])
    return dict(
        image_distance_mm=float(magnification * c['distance']),
        sensor_width_mm=float(cfg['width'] * magnification),
        image_pixel_mm=float(magnification * cfg['width'] / cfg['pixels']),
        nominal_f_number=c['focal'] / c['diameter'],
        on_axis_half_angle_deg=math.degrees(math.atan(0.5 * c['diameter'] / c['distance'])),
    )
