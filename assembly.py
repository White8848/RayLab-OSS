"""Engineering mode. Closed STEP solids, RGB luminous intensities and a virtual screen."""

import math
from functools import lru_cache
from pathlib import Path
import time
import uuid

import numpy as np

import assembly_gpu
from app_paths import WORK_DIR
from portable_trace import check_cancelled, trace_callbacks
from surface_tools import triangles_for, validate_surfaces
from light_sources import validate_sources, emitter_list
from camera_model import camera, projected_angle, sensor
from step_loader import load_cache, load_step, save_cache

ROOT = Path(__file__).resolve().parent
# A shared square emitter unless a lamp defines a per-channel die_layout.
DIES = [dict(estimated_center_mm=(0., 0.), estimated_size_mm=(1., 1.)) for _ in 'RGB']


@lru_cache(maxsize=4)
def _cached(path, stamp):
    parts = load_cache(path)
    for part in parts:
        part['mesh'].flags.writeable = False
    return parts


def get_parts(cfg):
    if not cfg.get('cache'):
        raise ValueError('请先导入 STEP 或 NPZ 网格，或打开已有工程。')
    file = Path(cfg['cache'])
    if not file.is_absolute():
        file = ROOT / file
    return _cached(str(file), file.stat().st_mtime_ns)


def material(name, kind='opaque', rho=0.65):
    return dict(
        name=name, kind=kind, rho=rho, specular=0., ior=1.5, mu_a=0., mu_s=0., g=0., loading=3.
    )


def default_project():
    """Blank template. Importing a model derives the screen and lamp positions."""
    return dict(
        cache='',
        materials=[],
        source=[0., 0., 0.],
        axis='+Y',
        led_size=0.0,
        rotation=0.0,
        mcd=[100., 100., 100.],
        detector=[0., 100., 0.],
        width=100.0,
        roi=40.0,
        angle=90.0,
        rays=1_000_000,
        pixels=101,
        max_bounces=384,
        seed=42,
        roi_mode='circle',
    )


def import_project(path, deflection=0.025, angle=0.16):
    p = Path(path).resolve()
    if p.suffix.lower() in ('.stp', '.step'):
        parts = load_step(p, deflection, angle)
        p = WORK_DIR / 'models' / (p.stem + '_' + uuid.uuid4().hex[:10] + '.npz')
        save_cache(p, parts)
    elif p.suffix.lower() == '.npz':
        parts = load_cache(p)
    else:
        raise ValueError('请使用 STEP、STP 或已处理的 NPZ 网格')
    if not parts:
        raise ValueError('网格中未找到实体')
    cfg = default_project()
    bbox = np.asarray([part['bbox'] for part in parts])
    lo, hi = bbox[:, 0].min(axis=0), bbox[:, 1].max(axis=0)
    x, _, z = (lo + hi) / 2
    w = float(max(hi - lo) * 1.15)
    cfg.update(
        cache=str(p),
        materials=[material(part['name']) for part in parts],
        width=w,
        roi=0.4 * w,
        source=[x, lo[1] - 0.05 * w, z],
        detector=[x, hi[1] + 0.001 * w, z],
    )
    return cfg


def validate(cfg, parts):
    if not len(parts) or len(cfg['materials']) != len(parts):
        raise ValueError('材料数必须与装配中的实体数一致')
    if any(key.startswith('dot_') for key in cfg):
        raise ValueError('旧版工程含有不支持的表面设置，请重新导入网格并设置表面属性。')
    if cfg['axis'] not in ('+Y', '-Y', '+X', '-X', '+Z', '-Z'):
        raise ValueError('请选择光轴')
    for k in ('source', 'detector', 'mcd'):
        a = np.asarray(cfg[k], dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError(k + ' 必须含三个有限数值')
    if cfg.get('roi_mode', 'circle') not in ('circle', 'face'):
        raise ValueError('未知的评价区域形状')
    from transport_config import check_transport
    check_transport(cfg, parts)
    validate_sources(cfg)
    camera(cfg)
    if not 0 <= cfg.get('cutoff', 1.0e-8) < 1:
        raise ValueError('光线权重阈值须在 [0,1) 之间')
    if (
        not 0 < cfg['angle'] <= 90
        or not 0 < cfg['width']
        or not 0 < cfg['roi']
        or cfg['roi'] > cfg['width'] / 2
        or not cfg['led_size'] >= 0
    ):
        raise ValueError('视锥半角须在 (0,90]，评价区半径不超过接收面半宽，光源尺寸不能为负')
    for key in ('width', 'led_size', 'rotation', 'angle', 'roi'):
        if not math.isfinite(cfg[key]):
            raise ValueError('参数必须为有限数值')
    if not 0.01 <= cfg.get('exponent', 1) <= 100:
        raise ValueError('光强余弦指数应为 0.01 至 100')
    for key, low, high in [
        ('pixels', 3, 2048),
        ('max_bounces', 1, 1024),
        ('rays', 1, 100000000),
        ('seed', 0, 2**32 - 1),
    ]:
        if not isinstance(cfg[key], int) or not low <= cfg[key] <= high:
            raise ValueError(f'{key} 范围应为 {low} 至 {high} 的整数')
    if cfg.get('roi_mode') == 'face':
        # Check compatibility before starting the solver, including on project open.
        face_mask(cfg, parts)
    normal, _, _ = assembly_gpu.basis(cfg['axis'])
    for lamp in emitter_list(cfg):
        if (
            lamp.get('enabled', True)
            and sum(lamp['mcd'])
            and np.dot(np.subtract(cfg['detector'], lamp['source']), normal) <= 0
        ):
            raise ValueError('探测器必须位于已启用光源的接收轴正向')
    for m, part in zip(cfg['materials'], parts):
        validate_surfaces(part, m)
        if m['kind'] not in ('opaque', 'glass', 'ignore'):
            raise ValueError('未知材料类型')
        for key in 'RGB':
            a = dict(m, **m.get('spectral', {}).get(key, {}))
            if not (
                0 <= a['rho'] <= 1
                and 0 <= a['specular'] <= 1
                and 1 <= a['ior'] <= 10
                and 0 <= a['mu_a'] <= 1e5
                and 0 <= a['mu_s'] <= 1e5
                and 0 <= a.get('loading', 3) <= 1000
                and -0.999 <= a['g'] <= 0.999
            ):
                raise ValueError(f"{a['name']} 的反射率、吸收或散射参数超出范围")


def face_label(cfg, english=False):
    face = cfg['roi_face']
    sight = face.get('sight', {}).get('enabled', False)
    if english:
        return f"Part {face['part']} / CAD face {face['id']}" + (" / Unblocked" if sight else "")
    return f"实体索引 {face['part']} · CAD 面 {face['id']}" + (" · 无遮挡区" if sight else "")


def face_mask(cfg, parts=None, *, notes=None):
    """Project one parallel CAD face onto detector pixel centres. IDs are zero-based."""
    spec = cfg.get('roi_face')
    index = spec.get('part') if isinstance(spec, dict) else None
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError('CAD 面评价需要 roi_face，实体索引 part 和面号 id 均从 0 开始')
    if parts is None:
        parts = get_parts(cfg)
    if index >= len(parts):
        raise ValueError('所选评价面的实体索引超出网格范围')
    part = parts[index]
    ids = triangles_for(part, {'type': 'cad', 'id': spec.get('id')})
    tri = np.asarray(part['mesh'])[ids].astype(np.float64)
    normal, u, v = assembly_gpu.basis(cfg['axis'])
    depth = tri @ normal
    if not np.isfinite(tri).all() or np.ptp(depth) > 1.e-5:
        raise ValueError('评价面必须是与接收器平行的 CAD 平面，请检查接收轴和面号')
    uv = (tri - np.asarray(cfg['detector'])) @ np.stack([u, v], axis=1)
    n, width = cfg['pixels'], cfg['width']
    if notes is not None and np.max(np.abs(uv)) > width / 2 + 1.e-5:
        notes.append('接收面未覆盖完整 CAD 面，指标只统计交集。')
    xy = ((np.arange(n) + .5) / n - .5) * width
    mask = np.zeros((n, n), dtype=bool)
    # Test only the pixel centres in each triangle's bounding box. Inclusive
    # signed edge tests retain shared edges, independent of triangle winding.
    eps = 32 * np.finfo(float).eps * width
    for t in uv:
        x0, y0 = np.searchsorted(xy, t.min(axis=0) - eps)
        x1, y1 = np.searchsorted(xy, t.max(axis=0) + eps, side='right')
        if x0 >= x1 or y0 >= y1:
            continue
        a, b, c = t
        ab, ac = b - a, c - a
        cross = ab[0] * ac[1] - ab[1] * ac[0]
        if cross == 0:
            continue
        x, y = xy[None, x0:x1], xy[y0:y1, None]
        inside = np.ones((y1-y0, x1-x0), dtype=bool)
        for p, q in ((a, b), (b, c), (c, a)):
            dx, dy = q - p
            side = dx * (y - p[1]) - dy * (x - p[0])
            tol = eps * (abs(dx) + abs(dy))
            inside &= side >= -tol if cross > 0 else side <= tol
        mask[y0:y1, x0:x1] |= inside
    if not mask.any():
        raise ValueError('接收面像素中心未落在指定 CAD 面投影内，请检查面号、位置和分辨率')
    if spec.get('sight', {}).get('enabled', False):
        from sight_roi import exclude_blocked
        exclude_blocked(cfg, parts, mask, xy, (normal, u, v), depth[0, 0])
    return mask


def project_stats(cfg, img, parts=None, *, notes=None):
    """Return (metrics, mask) for total, per-channel or pooled detector maps."""
    mode = cfg.get('roi_mode', 'circle')
    if mode not in ('circle', 'face'):
        raise ValueError('不支持该评价区域，请选择中心圆形或 CAD 面。')
    selected = face_mask(cfg, parts, notes=notes) if mode == 'face' else None
    return roi_stats(img, cfg['width'], cfg['roi'], face_mask=selected)


def roi_stats(img, width, radius, *, face_mask=None, include_tiles=False):
    # Integrate over approximately 1 mm square tiles. The mask is applied at
    # subcell centres, and edge tiles with only a sliver inside the ROI are omitted.
    n = img.shape[0]
    xy = ((np.arange(n) + 0.5) / n - 0.5) * width
    rad = np.hypot(xy[:, None], xy[None, :])
    if face_mask is not None:
        mask = np.asarray(face_mask, dtype=bool)
        if mask.shape != (n, n) or img.shape != mask.shape:
            raise ValueError('CAD 面掩膜与图像尺寸或评价模式不一致')
    else:
        mask = rad <= radius
    if not np.any(mask):
        raise ValueError('评价区域过小，请提高探测器分辨率')
    if face_mask is not None:
        tiles = min(n, max(1, round(width)))
    else:
        tiles = min(n, max(5, round(width / min(1.0, radius / 6))))
    j = np.floor((np.arange(n) + 0.5) * tiles / n).astype(int)
    code = (j[:, None] * tiles + j[None, :])[mask]
    cnt = np.bincount(code)
    good = cnt >= max(1, 0.55 * (n / tiles) ** 2)
    if not good.any():
        if face_mask is not None:
            raise ValueError('CAD 面投影没有覆盖率达到 55% 的面元')
        good = cnt > 0
    values = np.bincount(code, weights=img[mask])[good] / cnt[good]
    p10, p90 = np.percentile(values, [10, 90])
    central = rad <= max(0.15 * radius, width / n)
    if face_mask is not None:
        central &= mask
    center = img[central]
    outer = img[(rad >= 0.75 * radius) & mask]
    avg = img[mask].mean()
    return (
        dict(
            uniformity=float(p10 / p90 if p90 else 0.0),
            # Preserve the numeric fallback for optimizers, but distinguish
            # an undefined ratio from a measured zero in the UI and JSON.
            uniformity_valid=bool(p90 > 0),
            nonzero_tiles=int(np.count_nonzero(values)),
            cv=float(values.std() / values.mean() if values.mean() else 0.0),
            mean=float(avg),
            peak=float(values.max()),
            p10=float(p10),
            p90=float(p90),
            center=float(center.mean()) if center.size else 0.0,
            edge=float(outer.mean()) if outer.size else 0.0,
            tile_mm=width / tiles,
            tiles=int(len(values)),
            **({'tile_values': values} if include_tiles else {}),
        ),
        mask,
    )


def finalize_incident(cfg, result, mask):
    """Check every receiver against its independent tally, including after batch pooling."""
    from transport_config import incident_faces
    faces = incident_faces(cfg)
    if not faces:
        return
    grids, fluxes = result['incident_grids'], result['incident_fluxes']
    n = cfg['pixels']
    area = (cfg['width'] * .001 / n)**2
    surfaces = result.get('incident_surfaces', [None] * len(faces))
    if (grids.shape != (len(faces), n, n) or fluxes.shape != (len(faces),) or len(surfaces) != len(faces)
            or not np.isfinite(grids).all() or grids.min() < 0.
            or not np.isfinite(fluxes).all() or fluxes.min() < 0.):
        raise ArithmeticError('入射照度网格与各面独立积分不一致')
    # Only the original projected planes share the screen's evaluation mask.
    roi = mask if cfg.get('roi_mode') == 'face' else None
    rows = []
    for face, grid, flux, surface in zip(faces, grids, fluxes, surfaces):
        row = dict(part=face['part'], id=face['id'], flux_lm=float(flux))
        if surface is None:
            integral = grid.sum() * area
            stats, _ = roi_stats(grid, cfg['width'], cfg['roi'], face_mask=roi)
        else:
            from surface_receiver import cell_areas, metrics
            cells = cell_areas(surface)
            integral = np.dot(grid.ravel(), cells) * 1.e-6
            stats = metrics(grid.ravel(), cells)
            row.update(mapping='surface', area_mm2=float(cells.sum()), bidirectional=True)
        if not math.isclose(integral, flux, rel_tol=1.e-8, abs_tol=1.e-12):
            raise ArithmeticError(f"零件 {face['part']} · 面 {face['id']} 的照度积分与入射通量不一致")
        rows.append(dict(row, metrics_lx=stats))
    result.update(incident_results=rows, incident_grid=grids[0], incident_flux=rows[0]['flux_lm'],
                  incident_metrics=rows[0]['metrics_lx'])


def simulate(cfg, parts=None, *, cancelled=None, progress=None):
    """Trace active channels. progress(done, total) may run on a CPU worker."""
    t0 = time.perf_counter()
    check_cancelled(cancelled)
    if parts is None:
        parts = get_parts(cfg)
    check_cancelled(cancelled)
    validate(cfg, parts)
    details = {}
    hist, sums, loss, paths, colors, device, flux, source_budget = assembly_gpu.run(
        cfg, parts, DIES, details=details, **trace_callbacks(cancelled, progress)
    )
    check_cancelled(cancelled)
    n = cfg['rays']
    if not np.allclose(source_budget[:, 3:].sum(axis=1), source_budget[:, 2], rtol=1e-8, atol=1e-12):
        raise ArithmeticError('独立光源光通量不守恒')
    if not (
        np.isfinite(sums).all()
        and np.isfinite(hist).all()
        and np.isfinite(loss).all()
        and np.allclose(sums[:, :4].sum(axis=1), n * (flux > 0), rtol=1e-8, atol=1e-7)
        and np.allclose(hist[:, 0].sum(axis=(1, 2)), sums[:, 0], rtol=1e-8, atol=1e-7)
        and np.allclose(hist[:, 1].sum(axis=(1, 2)), sums[:, 4], rtol=1e-8, atol=1e-7)
        and np.allclose(loss.sum(axis=1), sums[:, 2], rtol=1e-8, atol=1e-7)
    ):
        raise ArithmeticError('未通过光通量守恒或探测器独立核对')
    lm = flux / n
    energy = sums * lm[:, None]
    totals = energy.sum(axis=0)
    area = (cfg['width'] * 0.001 / cfg['pixels']) ** 2
    projected = projected_angle(cfg)
    rgb = hist[:, 0] * lm[:, None, None] / area
    rgb_L = hist[:, 1] * lm[:, None, None] / area / projected
    luminance = rgb_L.sum(axis=0)
    grid = rgb.sum(axis=0)
    notes = []
    metrics, mask = project_stats(cfg, luminance, parts, notes=notes)
    check_cancelled(cancelled)
    finalize_incident(cfg, details, mask)
    details['exit_metrics'] = roi_stats(grid, cfg['width'], cfg['roi'],
                                        face_mask=mask if cfg.get('roi_mode') == 'face' else None)[0]
    if 'part_incident' in details:
        remaining = details['part_incident'] - details['part_reflected'] - details['part_transmitted'] - details['part_surface_absorbed']
        if np.any(remaining < -1e-8*flux.sum()) or remaining.sum()>totals[3]+1e-8*flux.sum():
            raise ArithmeticError('表面入射、反射、透射与吸收账目不一致')
        details['part_unresolved'] = np.maximum(remaining,0.)
    metrics.update(roi_flux=float(grid[mask].sum() * area), efficiency=float(totals[0] / flux.sum()))
    if totals[3] / flux.sum() > 0.001:
        notes.append(f'未解算占比 {totals[3]/flux.sum():.2%}，请增加交互上限并检查实体接触。')
    if totals[9] / flux.sum() > 0.0001:
        notes.append('检测到介质边界丢失或相交，请检查网格和装配。')
    if not metrics['mean']:
        notes.append('评价区未收到视锥内光线，请检查光源、光轴、材料及接收器。')
    if camera(cfg)['enabled'] and (luminance[mask] == 0).mean() > 0.05:
        notes.append('入瞳采样稀疏。增大每色光线数或减少像素，再做独立批次收敛检验。')
    elif (luminance[mask] == 0).mean() > 0.05:
        notes.append('视锥内有较多暗像素，请提高光线数或降低分辨率再判断。')
    result = dict(
        grid=grid,
        luminance=luminance,
        rgb=rgb,
        rgb_luminance=rgb_L,
        roi_mask=mask,
        paths=paths,
        path_rgb=colors,
        parts=parts,
        metrics=metrics,
        backend=device,
        **details,
        seconds=time.perf_counter() - t0,
        warning=' '.join(notes),
        emitted=float(flux.sum()),
        channel_flux=flux,
        channel_budget=energy[:, :4],
        part_absorbed=lm @ loss,
        source_budget=source_budget,
        total_rays=int(len(source_budget) * n),
        camera_sensor=sensor(cfg) if camera(cfg)['enabled'] else None,
    )
    for key, value in zip(
        (
            'captured',
            'escaped',
            'absorbed',
            'truncated',
            'cone_flux',
            'reflected_flux',
            'scatter_flux',
            'direct_flux',
            '_unused',
            'boundary_flux',
            'wall_flux',
        ),
        totals,
    ):
        if key != '_unused':
            result[key] = float(value)
    check_cancelled(cancelled)
    return result
