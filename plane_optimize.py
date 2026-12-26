"""Constrained C³ optical surface search within an ellipse or a fixed outline."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import cos, radians, sin

import numpy as np

import assembly
from assembly_gpu import basis
from optimize_mesh import PlaneDomain, SCALES, height_at, height_bounds, plane_axes
from surface_tools import mesh_tag


class _UnreliableTrace(ValueError):
    """A trial can fail optical checks even when the baseline was valid."""


@dataclass(frozen=True)
class Settings:
    radius: float = 0.
    outward: float = 0.6
    inward: float = 0.6
    wall: float = 0.4
    retention: float = 0.95
    field: str = 'grid'
    rounds: int = 5
    rays: int = 200_000
    move_center: bool = True
    max_offset: float = 2.5
    elliptical: bool = True
    min_aspect: float = .55
    asymmetric: bool = True
    dark_weight: float = .5
    contour: tuple = ()

    def __post_init__(self):
        if len(self.contour):
            from contour_io import normalize_contour
            from optimize_region import region_frame
            polygon = normalize_contour(self.contour)
            object.__setattr__(self, 'contour', tuple(map(tuple, polygon.tolist())))
            # This is a characteristic scale for the basis, not a clipping circle.
            object.__setattr__(self, 'radius', region_frame(polygon)[1])

    def check(self):
        if any(not isinstance(v, bool) for v in (self.move_center, self.elliptical, self.asymmetric)):
            raise ValueError('偏心、椭圆和坡度开关必须为布尔值。')
        if self.field not in ('grid', 'luminance'):
            raise ValueError('请选择出射屏照度或正面亮度。')
        if not (0 < self.radius < np.inf and 0 <= self.wall < np.inf
                and 0 <= self.inward < np.inf and 0 <= self.outward < np.inf
                and max(self.inward, self.outward) > 0 and 0 < self.retention <= 1):
            raise ValueError('请检查半径、壁厚与保留率，至少允许一个方向变形。')
        if not (type(self.rounds) is int and type(self.rays) is int
                and 1 <= self.rounds <= 30 and 10_000 <= self.rays <= 10_000_000):
            raise ValueError('请设置 1–30 轮搜索，每色光线 1 万至 1000 万条。')
        if not (0 <= self.max_offset < np.inf and .25 <= self.min_aspect <= 1
                and 0 <= self.dark_weight <= 1):
            raise ValueError('偏心距离必须非负，短长轴比须在 25%–100%，暗区权重须在 0–100%。')


@dataclass(frozen=True)
class _Shape:
    offset: tuple = (0., 0.)
    aspect: float = 1.
    angle: float = 0.


def _shapes(s, current, generation, target):
    """Poll nearby shapes. Couple translation with rotation to clear nearby edges."""
    move = s.move_center and s.max_offset > 0
    stretch = s.elliptical and s.min_aspect < 1
    decay = .68**generation
    center = np.array(current.offset)
    step = min(s.max_offset, s.radius * .4) * decay
    base_angle = current.angle
    if move:
        # Alternate axial and diagonal steps; a single step can move both axes.
        for direction in range(45 * (generation % 2), 360, 90):
            a = radians(direction)
            uv = center + step * np.array([cos(a), sin(a)])
            uv *= min(1., s.max_offset / max(np.linalg.norm(uv), 1.e-12))
            yield _Shape(tuple(map(float, uv)), current.aspect, base_angle)
        if generation == 0:
            yield _Shape(target, current.aspect, base_angle)
    if stretch:
        da = (1 - s.min_aspect) * decay
        narrower = max(s.min_aspect, current.aspect - da)
        wider = min(1., current.aspect + da)
        if current.aspect == 1.:
            for a in (0., 45., 90., 135.):
                yield _Shape(current.offset, narrower, a)
        else:
            yield _Shape(current.offset, narrower, base_angle)
            yield _Shape(current.offset, wider, base_angle if wider < 1 else 0.)
            for sign in (-1, 1):
                yield _Shape(current.offset, current.aspect, (base_angle + sign * 45 * decay) % 180)
        if move and generation == 0:
            for a in (0., 45., 90., 135.):
                yield _Shape(target, s.min_aspect, a)
                yield _Shape(tuple(x * .5 for x in target), (1 + s.min_aspect) / 2, a)


def _hotspot(cfg, info, mask, img, max_offset):
    """Project the bright region along the viewing axis for one starting point."""
    normal, u, v = basis(cfg['axis'])
    n = info['normal']
    if abs(n @ normal) < .1 or max_offset == 0:
        return (0., 0.)
    # Integrating the excess over the upper decile reduces single-pixel noise.
    w = np.maximum(img - np.percentile(img[mask], 90), 0.) * mask
    if w.sum() <= 0:
        return (0., 0.)
    x = ((np.arange(len(img)) + .5) / len(img) - .5) * cfg['width']
    delta = (cfg['detector'] - info['center'] +
             (u * (w.sum(axis=0) @ x) + v * (w.sum(axis=1) @ x)) / w.sum())
    uv = plane_axes(n).T @ (delta - normal * ((delta @ n) / (normal @ n)))
    uv *= min(1., max_offset / max(np.linalg.norm(uv), 1.e-12))
    return tuple(map(float, uv))


def _gain(base, metrics, weight):
    # Absolute signals on the same fixed tiles, plus the lower percentile across
    # all tiles. Avoid huge relative rewards for barely illuminated baselines.
    floor = .1 * base['mean']
    dark = sum((metrics[k] - base[k]) / max(base[k], floor)
               for k in ('dark_mean', 'p10')) / 2
    cv = (base['cv'] - metrics['cv']) / max(base['cv'], .01)
    uniformity = (metrics['uniformity'] - base['uniformity']) / max(base['uniformity'], .1)
    return (1 - weight) * (cv + uniformity) / 2 + weight * dark


def _eligible(base, metrics, settings):
    return (metrics['mean'] >= base['mean'] * settings.retention
            and metrics['cv'] < base['cv'] and metrics['uniformity'] >= base['uniformity']
            and _gain(base, metrics, settings.dark_weight) > 0.)


def check_face(project, index, face):
    material = project['materials'][index]
    if material['kind'] == 'ignore':
        raise ValueError('不能优化已忽略的实体。')
    roi = project.get('roi_face') or {}
    if project.get('roi_mode') == 'face' and (roi['part'], roi['id']) == (index, face):
        raise ValueError('选中面正在用作平面评价区。请改用固定圆形评价区或其他平面。')
    for rule in material.get('surfaces', []):
        if rule['selector']['type'] not in ('cad', 'all'):
            raise ValueError('此零件含有依赖三角片编号的表面设置。请改用 CAD 面或整个零件。')


def profile(radius, coefficients, *, minor=False):
    r = np.linspace(-radius, radius, 401)
    return r, height_at(coefficients, 0., r / radius) if minor else height_at(coefficients, r / radius, 0.)


def optimize(project, parts, index, face, settings, progress=None, cancelled=None):
    """Use paired samples for search, then rerun both designs on fresh seeds."""
    settings.check()
    check_face(project, index, face)
    assembly.validate(project, parts)
    cfg = deepcopy(project)
    # Original selectors have been verified. CAD ordinals survive subdivision,
    # unlike the checksum of the old triangle array.
    selectors = [r['selector'] for r in cfg['materials'][index].get('surfaces', [])]
    tagged = [s for s in selectors if s.pop('tag', None)]
    trace_cfg = dict(cfg, auto_mode='fixed', rays=settings.rays)
    seed = int(cfg.get('seed', 42))
    dimensions = len(SCALES) + (2 if settings.asymmetric else 0)
    total = 5 + sum(2 * dimensions + len(list(_shapes(settings, _Shape(), g, (0., 0.))))
                    for g in range(settings.rounds))
    count = 0
    history = []
    mask = None
    dark = None
    backend = None

    def update(message, **extra):
        if cancelled and cancelled():
            raise InterruptedError('已停止，本次未保存任何工程。')
        if progress:
            progress(dict(message=message, done=count, total=total, **extra))

    def measure(img):
        nonlocal dark
        stats, _ = assembly.roi_stats(
            img, cfg['width'], cfg['roi'], face_mask=mask if cfg.get('roi_mode') == 'face' else None,
            include_tiles=True)
        values = stats['tile_values']
        if dark is None:
            # Never select a different dark region for a candidate or a validation seed.
            dark = np.argsort(values, kind='stable')[:(len(values) + 9) // 10]
        stats['dark_mean'] = float(values[dark].mean())
        return {k: stats[k] for k in ('mean', 'cv', 'uniformity', 'tiles', 'p10', 'dark_mean')}

    def trace(model, key, rays, message):
        nonlocal mask, backend
        update(message)
        result = assembly.simulate(dict(trace_cfg, seed=key, rays=rays), model)
        if mask is None:
            mask = result['roi_mask']
            backend = result['backend']
        if not np.array_equal(mask, result['roi_mask']):
            raise _UnreliableTrace('形变改变了评价区域，请切换为固定的评价范围。')
        if result['backend'] != backend:
            raise ValueError('计算设备在优化期间发生切换，请选择固定后端重试。')
        if (result['emitted'] <= 0 or result['truncated'] > .001 * result['emitted']
                or result['boundary_flux'] > .0001 * result['emitted']):
            raise _UnreliableTrace('未解算光通量过高或介质边界异常，请检查模型接触和交互次数。')
        img = result[settings.field]
        return img, measure(img)

    update('检查平面、间隙与壁厚…')
    domain = PlaneDomain(parts, index, face)
    origin = domain.info['center']
    if settings.contour:
        from optimize_mesh import check_contour
        from optimize_region import region_frame
        settings = replace(settings, contour=check_contour(parts[index], face, settings.contour))
        anchor, _, edge_width = region_frame(settings.contour)
        origin = origin + domain.axes @ anchor

    def geometry(shape, resolution=48):
        if settings.contour:
            patch = domain.region_patch(settings.contour, resolution=resolution, **asdict(shape))
        else:
            patch = domain.patch(settings.radius, resolution=resolution, **asdict(shape))
        out, inward = patch.limits(settings.outward, settings.inward, settings.wall)
        if max(out, inward) <= 0:
            raise ValueError('当前间隙和最小壁厚不允许变形。请缩小变形区域或调整约束。')
        return patch, out, inward

    shape = _Shape()
    # When the centered circle touches an obstacle, a shifted ellipse may still fit.
    try:
        patch, out, inward = geometry(shape)
    except ValueError as first_error:
        if settings.contour:
            # Position and rotation only change the internal field in this mode.
            raise
        for alternative in dict.fromkeys(_shapes(settings, shape, 0, (0., 0.))):
            update('寻找符合边界和壁厚要求的变形区域…')
            try:
                patch, out, inward = geometry(alternative)
            except ValueError:
                continue
            shape = alternative
            break
        else:
            raise first_error
    original, base = trace(parts, seed, settings.rays, '计算原始平面…')
    count += 1
    if base['tiles'] < 2 or base['mean'] <= 0:
        raise ValueError('评价区无有效信号或不足两个采样格，请检查光源、材料和接收屏。')
    best, image = base, original
    target = (_hotspot(cfg, dict(domain.info, center=origin), mask, original, settings.max_offset)
              if settings.move_center else (0., 0.))
    coeff = np.zeros(dimensions)
    update('原始平面已计算', original=original, best=image, base=base, metrics=best,
           coefficients=coeff.tolist(), shape=asdict(shape), limits=(out, inward))
    seen = set()
    leaders = {}
    rejected = infeasible = 0
    score = 0.

    def consider(location, domain_patch, trial, status):
        nonlocal rejected, best, coeff, image, shape, patch, out, inward, score
        mesh, plus, minus = domain_patch
        low, high = height_bounds(trial)
        # The profile is linear in all coefficients. Rescale it as a unit to
        # fit a tighter gap when moving the patch or increasing its tilt.
        if low < -minus or high > plus:
            if location == shape and not np.any(trial[3:]):
                return
            factor = min(plus / high if high > 0 else 1., -minus / low if low < 0 else 1.)
            trial = trial * (factor * (1. - 1.e-10))
        key = (location, tuple(trial))
        if key in seen or not np.any(trial):
            return
        seen.add(key)
        try:
            candidate, metrics = trace(mesh.deform(trial), seed, settings.rays, status)
        except _UnreliableTrace as exc:
            rejected += 1
            update(f'已跳过 {rejected} 个候选。{exc}')
            return
        if not _eligible(base, metrics, settings):
            return
        value = _gain(base, metrics, settings.dark_weight)
        for criterion, rank in [('score', value), ('dark', metrics['dark_mean']),
                                ('uniformity', metrics['uniformity']), ('contrast', -metrics['cv'])]:
            if criterion not in leaders or rank > leaders[criterion][0]:
                leaders[criterion] = (rank, key)
        if value > score:
            coeff, best, image, score = trial, metrics, candidate, value
            shape, patch, out, inward = location, mesh, plus, minus

    for generation in range(settings.rounds):
        status = f'第 {generation + 1} / {settings.rounds} 轮'
        for i in range(dimensions):
            parent = coeff.copy()
            tilted = i >= len(SCALES)
            scale = .42 if tilted else SCALES[i]
            step = min(settings.radius * scale * .09, max(out, inward) * .45) * .68**generation
            for sign, capacity in ((-1, inward), (1, out)):
                trial = parent.copy()
                trial[i] += sign * (step if tilted else min(step, capacity + abs(parent[i])))
                consider(shape, (patch, out, inward), trial, status +
                         (' · 调整两侧坡度' if tilted else ' · 调整曲面高度'))
                count += 1
        # Hold coefficients fixed while comparing positions and orientations.
        parent = coeff.copy()
        tried = {shape}
        for location in _shapes(settings, shape, generation, target):
            count += 1
            if location in tried:
                continue
            tried.add(location)
            update(status + ' · 检查偏心与轴比')
            try:
                test = geometry(location)
            except ValueError:
                infeasible += 1
                continue
            if np.any(parent):
                consider(location, test, parent, status + ' · 搜索位置与形状')
            else:
                # Translation has no effect on a flat sheet. Seed real profiles
                # of either sign so an off-axis solution is reachable from rest.
                for sign, capacity in ((-1, test[2]), (1, test[1])):
                    h = min(capacity, settings.radius * .08) * .68**generation
                    trial = np.zeros(dimensions)
                    trial[0] = sign * h
                    consider(location, test, trial, status + ' · 尝试偏心曲面')
        row = dict(round=generation + 1, coefficients=coeff.tolist(), metrics=best,
                   shape=asdict(shape), limits=(out, inward), score=score)
        history.append(row)
        update(f'第 {generation + 1} / {settings.rounds} 轮完成', best=image, **row)

    if not np.any(coeff):
        reason = f'有 {rejected} 个候选未通过光学检查。' if rejected else ''
        update(reason + '没有找到满足保留率且更均匀的曲面，保留原平面。', finished=True)
        return None
    # A noisy percentile can promote a lucky trial. Rank the distinct leaders
    # on one common, fresh batch, leaving both final validation seeds untouched.
    shortlist = list(dict.fromkeys(key for _, key in leaders.values()))
    ranking = []
    if len(shortlist) > 1:
        total += 1 + len(shortlist)
        key = (seed + 0x6A09E667) % 2**32
        _, reference = trace(parts, key, 3 * settings.rays, '加密网格，重新比较入围曲面…')
        count += 1
        if reference['mean'] <= 0:
            raise ValueError('重新比较时评价区无有效光线，请增加每色光线数。')
        top = 0.
        for j, (location, params) in enumerate(shortlist):
            try:
                screen, _, _ = geometry(location, resolution=96)
                sample = screen.deform(params)
            except ValueError:
                infeasible += 1
                count += 1
                continue
            try:
                _, metrics = trace(sample, key, 3 * settings.rays, f'比较入围曲面 {j+1} / {len(shortlist)}')
            except _UnreliableTrace:
                rejected += 1
                count += 1
                continue
            count += 1
            value = _gain(reference, metrics, settings.dark_weight)
            ranking.append(dict(seed=key, baseline=reference, candidate=metrics, score=value,
                                shape=asdict(location), coefficients=list(params)))
            if _eligible(reference, metrics, settings) and value > top:
                top, shape, coeff = value, location, np.asarray(params)
        if not top:
            update('入围曲面未通过加密比较，保留原平面。可增加光线数再试。', finished=True)
            return None
    update('正在进行独立复核…')
    refined, out, inward = geometry(shape, resolution=96)
    variant = refined.deform(coeff)
    checks = []
    pooled = [np.zeros_like(original), np.zeros_like(original)]
    rays = 3 * settings.rays
    for j in range(2):
        key = (seed + (j + 1) * 0x9E3779B9) % 2**32
        pair = []
        for k, model in enumerate((parts, variant)):
            name = '候选曲面' if k else '原平面'
            img, stats = trace(model, key, rays, f'独立复核 {j + 1} / 2 · {name}')
            if stats['mean'] <= 0:
                raise ValueError('复核时评价区无有效光线，请增加每色光线数。')
            pooled[k] += .5 * img
            pair.append(stats)
            count += 1
        checks.append(dict(seed=key, baseline=pair[0], candidate=pair[1]))
    base, best = map(measure, pooled)
    passed = (_eligible(base, best, settings)
              and all(c['candidate']['cv'] < c['baseline']['cv']
                      and c['candidate']['mean'] >= c['baseline']['mean'] * settings.retention
                      for c in checks))
    if not passed:
        message = '候选未通过均匀性、综合评分或保留率复核，保留原平面。可增加光线数再试。'
    elif best['dark_mean'] <= base['dark_mean']:
        message = '复核通过，但原暗区均值未提高。可增加暗区权重后重试。'
    else:
        message = '两组独立复核通过，可另存曲面工程。'
    update(message, original=pooled[0], best=pooled[1], base=base, metrics=best,
           coefficients=coeff.tolist(), shape=asdict(shape), limits=(out, inward), finished=True, passed=passed)
    if not passed:
        return None
    for selector in tagged:
        selector['tag'] = mesh_tag(variant[index])
    report = dict(version=3 if settings.contour else 2, part=index, face=face, center_mm=refined.center.tolist(),
                  outward_normal=refined.normal.tolist(), settings=asdict(settings), backend=backend,
                  original_center_mm=domain.info['center'].tolist(), shape=asdict(shape),
                  plane_axes=plane_axes(refined.normal).T.tolist(),
                  dark_tile_indices=dark.tolist(), dark_tile_order='valid tiles in row-major order',
                  dark_objective='mean of relative P10 and fixed bottom-decile mean gains, denominator >= 0.1 * baseline mean',
                  outward_limit_mm=float(out), inward_limit_mm=float(inward),
                  formula='sum(c_i * max(0, 1 - (X^2 + Y^2)/s_i^2)^4) + 3*(9/8)^4 * (tu*X + tv*Y) * max(0, 1-X^2-Y^2)^4',
                  coordinates='X,Y are local coordinates along the major/minor axes divided by their respective semiaxes. Rotate U toward V by angle degrees about center_mm.',
                  scales=list(SCALES), coefficient_order=['c0','c1','c2','tu','tv'][:dimensions],
                  minor_radii_mm=[s * settings.radius * shape.aspect for s in SCALES],
                  radii_mm=[s * settings.radius for s in SCALES], coefficients_mm=coeff.tolist(),
                  height_range_mm=list(map(float, height_bounds(coeff))),
                  search_seed=seed, history=history, rejected_trials=rejected, infeasible_shapes=infeasible,
                  ranking=ranking, verification_rays=rays,
                  verification=checks, baseline=base, candidate=best)
    if settings.contour:
        report.update(region='contour', contour_uv_mm=settings.contour, edge_width_mm=edge_width,
                      field_origin_mm=origin.tolist(), height_bounds_mm=report.pop('height_range_mm'),
                      formula='window * (' + report['formula'] + ')',
                      coordinates='x,y are local mm measured from center_mm along rotated axes, divided by radius and radius*aspect. (X,Y)=(x,y)/sqrt(1+x²+y²).',
                      window='Zero outside. Inside multiply (1-max(0,1-q)^4)^2 over all segments. q=d²+t⁴/(t²+0.01), with normal distance d and tangential overrun t in units of edge_width_mm.')
        report.pop('radii_mm')
        report.pop('minor_radii_mm')
    else:
        report['region'] = 'ellipse'
    return cfg, variant, report
