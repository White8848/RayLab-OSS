"""Batch studies for RayLab. No Qt or GPU context is needed to import this module.

scan = run_scan(cfg, {'angle': [30., 45., 60.]}, rays=300000)
if scan['best_index'] is not None:
    cfg = candidate_project(scan, scan['best_index'])
conv = run_convergence(cfg, batch_rays=400000, max_batches=12)
export_study(conv, 'convergence.json')
"""

from copy import deepcopy
import csv
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from portable_trace import TraceCancelled

LIMITATION = '统计误差仅描述蒙特卡洛抽样波动，不含材料、几何、网格、截断或模型系统误差。'
MATERIALS = {
    'loading': ('扩散粉添加量 (‰)', 0.0, 1000.0, 1.5, 6.0, 3.0),
    'mu_s': ('3‰ 散射系数 (1/mm)', 0.0, 1e5, 0.0, 5.0, 0.0),
    'mu_a': ('吸收系数 (1/mm)', 0.0, 1e5, 0.0, 0.05, 0.0),
    'g': ('各向异性因子', -0.999, 0.999, 0.0, 0.9, 0.0),
    'ior': ('折射率', 1.0, 10.0, 1.4, 1.6, 1.5),
    'rho': ('反射率', 0.0, 1.0, 0.5, 1.0, 0.65),
    'specular': ('镜面分量', 0.0, 1.0, 0.0, 1.0, 0.0),
    'roughness': ('微法线 RMS 角 (°)', 0.0, 45.0, 0.0, 20.0, 0.0),
}


def parameters(project):
    """Return available numeric parameters without silently masking RGB overrides."""
    catalog = {}

    def add(key, spec, path, current, prefix=''):
        name, lo, hi, first, last, default = spec
        catalog[key] = dict(
            title=prefix + name,
            path=path,
            lower=lo,
            upper=hi,
            start=first,
            end=last,
            current=float(current.get(path[-1], default)),
        )

    for i, mat in enumerate(project['materials']):
        if mat['kind'] == 'ignore':
            continue
        fields = ('rho', 'specular') if mat['kind'] == 'opaque' else ('loading', 'mu_s', 'mu_a', 'g', 'ior')
        title = f"{i + 1} {mat['name']}"
        add(
            f'materials.{i}.roughness',
            MATERIALS['roughness'],
            ['materials', i, 'roughness'],
            mat,
            title + ' · ',
        )
        for j, rule in enumerate(mat.get('surfaces', [])):
            label = rule.get('name') or f'表面 {j+1}'
            for field in ['roughness', 'rho', 'specular'] if rule.get('mode') == 'coat' else ['roughness']:
                add(
                    f'materials.{i}.surfaces.{j}.{field}',
                    MATERIALS[field],
                    ['materials', i, 'surfaces', j, field],
                    rule,
                    f'{title} · {label} · ',
                )
        for field in fields:
            path = ['materials', i, field]
            key = f'materials.{i}.{field}'
            spectral = mat.get('spectral', {})
            overrides = [c for c in 'RGB' if field in spectral.get(c, {})]
            if len(overrides) < 3:
                suffix = '共用值 · ' if overrides else ''
                add(key, MATERIALS[field], path, mat, title + ' · ' + suffix)
            for c in overrides:
                add(
                    key + '.' + c,
                    MATERIALS[field],
                    ['materials', i, 'spectral', c, field],
                    spectral[c],
                    f'{title} · {c} · ',
                )
    camera = project.get('camera') or {}
    if camera.get('enabled'):
        add(
            'camera.diameter',
            ('相机 · 入瞳直径 (mm)', 0.001, 1e7, 8.0, 24.0, 16.0),
            ['camera', 'diameter'],
            camera,
        )
        lower = float(camera.get('focal', 16.0)) + 0.001
        add(
            'camera.distance',
            ('相机 · 物距 (mm)', lower, 1e7, max(40.0, lower), max(120.0, lower + 40.0), 60.0),
            ['camera', 'distance'],
            camera,
        )
    else:
        add('angle', ('观察半角 (°)', 0.000001, 90.0, 10.0, 90.0, 90.0), ['angle'], project)
    for i, lamp in enumerate([project, *project.get('extra_sources', [])]):
        if not lamp.get('enabled', True) or not any(lamp['mcd']):
            continue
        title = '主光源' if not i else f'附加光源 {i}'
        prefix = f'extra_sources.{i-1}.' if i else ''
        path = ['extra_sources', i - 1] if i else []
        add(
            prefix + 'rotation',
            (title + '旋转角 (°)', -360.0, 360.0, 0.0, 270.0, 0.0),
            path + ['rotation'],
            lamp,
        )
        add(prefix + 'tilt', (title + '倾角 (°)', 0.0, 180.0, 0.0, 20.0, 0.0), path + ['tilt'], lamp)
        if lamp.get('source_mode', 'cosine') == 'cosine':
            add(
                prefix + 'exponent',
                (title + '余弦指数', 0.01, 100.0, 0.75, 1.35, 1.0),
                path + ['exponent'],
                lamp,
            )
    return catalog


def _set(cfg, path, value):
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


def _positive(value, name, upper):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= value <= upper:
        raise ValueError(f'{name}须为 1 至 {upper} 的整数')
    return int(value)


def _solver(fn, cancelled):
    if fn is None:
        from assembly import simulate

        return lambda cfg: simulate(cfg, cancelled=cancelled)
    return fn


def _details(result):
    data = dict(
        seconds=float(result['seconds']),
        backend=str(result['backend']),
        warning=str(result.get('warning', '')),
    )
    if 'total_rays' in result:
        data['total_rays'] = int(result['total_rays'])
    return data


def _candidate(study, params):
    cfg = deepcopy(study['project'])
    for key, value in params.items():
        _set(cfg, study['parameters'][key]['path'], value)
    cfg['rays'] = study['rays']
    return cfg


def candidate_project(study, index):
    """Replay a completed grid row using exactly its ray count, seed and input model."""
    if study['mode'] != 'scan' or not 0 <= index < len(study['rows']):
        raise ValueError('请选择已经计算的扫描方案')
    return _candidate(study, study['rows'][index]['params'])


def run_scan(
    project,
    axes,
    *,
    min_mean=0.0,
    max_center_error=0.0,
    rays=None,
    cancelled=None,
    on_row=None,
    simulate=None,
):
    """Cartesian search. All scenarios reuse the same seed to reduce comparison noise."""
    if not 1 <= len(axes) <= 2:
        raise ValueError('每次请选择一个或两个不同的变量')
    if not math.isfinite(min_mean) or min_mean < 0:
        raise ValueError('平均亮度下限须为非负有限数值')
    if not math.isfinite(max_center_error) or max_center_error < 0:
        raise ValueError('中心相对外圈的偏差限值必须是非负有限数值')
    rays = _positive(project['rays'] if rays is None else rays, '每通道光线数', 100_000_000)
    catalog = parameters(project)
    values = {}
    for key, samples in axes.items():
        if key not in catalog:
            raise ValueError(f'当前工程不可扫描参数 {key}')
        var = catalog[key]
        samples = [float(x) for x in samples]
        if not samples or len(set(samples)) != len(samples):
            raise ValueError(f"{var['title']} 必须有取值且不可重复")
        if any(not var['lower'] <= x <= var['upper'] for x in samples):
            raise ValueError(f"{var['title']} 超出可用范围 [{var['lower']:g}, {var['upper']:g}]")
        values[key] = samples
    study = dict(
        mode='scan',
        project=deepcopy(project),
        rays=rays,
        min_mean=float(min_mean),
        axes=values,
        parameters={key: catalog[key] for key in axes},
        rows=[],
        best_index=None,
        status='completed',
        limitation=LIMITATION,
        max_center_error=float(max_center_error),
        criterion='在满足平均亮度下限、中心与外圈偏差限值且有有效信号的已算网格点中最大化 U，相同 U 时优先亮度高者。',
    )
    solve = _solver(simulate, cancelled)
    best = None
    for index, coordinates in enumerate(product(*values.values())):
        if cancelled and cancelled():
            study['status'] = 'cancelled'
            break
        params = dict(zip(values, coordinates))
        cfg = _candidate(study, params)
        try:
            result = solve(cfg)
        except TraceCancelled:
            study['status'] = 'cancelled'
            break
        metrics = result['metrics']
        mean, u = float(metrics['mean']), float(metrics['uniformity'])
        if not (math.isfinite(mean) and math.isfinite(u)):
            raise ArithmeticError('仿真产生非有限亮度或均匀度，已停止扫描')
        feasible = bool(mean > 0 and mean >= min_mean and metrics['p90'] > 0)
        center, edge = float(metrics.get('center', 0)), float(metrics.get('edge', 0))
        ratio = center / edge if edge > 0 else None
        if max_center_error:
            feasible = feasible and ratio is not None and abs(ratio - 1.0) <= max_center_error
        row = dict(
            index=index,
            params=params,
            seed=cfg['seed'],
            rays=rays,
            feasible=feasible,
            center=center,
            edge=edge,
            center_edge=ratio,
            **{k: float(metrics[k]) for k in ('uniformity', 'mean', 'cv', 'p10', 'p90', 'efficiency')},
            **_details(result),
        )
        del result
        study['rows'].append(row)
        if feasible and (best is None or (u, mean) > best):
            study['best_index'] = index
            best = (u, mean)
        if on_row:
            on_row(deepcopy(row))
    return study


def _seeds(seed, n, rays, lamps=(0,)):
    # assembly.cu mixes ray index with seed by XOR. Avoid reusing index blocks
    # in a given source/channel even when a user selects a very large batch.
    block = 1 << (rays - 1).bit_length()
    if n * block * len(lamps) > 2**32:
        raise ValueError('批次数与每批光线数组合超过当前随机流容量，请减少其中一项')
    used, seeds = set(), []
    candidate = int(seed)
    while len(seeds) < n:
        # Match assembly_gpu.py's seed offsets, including extra emitters.
        keys = {(((candidate + i * 0x85EBCA6B) * 0x9E3779B9) & 0xFFFFFFFF) // block for i in lamps}
        if len(keys) == len(lamps) and used.isdisjoint(keys):
            used.update(keys)
            seeds.append(candidate)
        candidate = (candidate + 1) & 0xFFFFFFFF
        if (candidate - int(seed)) % 2**32 > 100000:
            raise ValueError('无法安排独立随机流，请减少光源、批次或单批光线数')
    return seeds


def _tile_values(img, mask, width, metrics):
    """Compress one grid to the exact ROI tile means for delete-one resampling."""
    n = img.shape[0]
    tiles = round(width / metrics['tile_mm'])
    ids = np.floor((np.arange(n) + 0.5) * tiles / n).astype(np.int32)
    codes = (ids[:, None] * tiles + ids[None, :])[mask]
    count = np.bincount(codes)
    good = count >= max(1, 0.55 * (n / tiles) ** 2)
    if not good.any():
        good = count > 0
    values = np.bincount(codes, weights=img[mask])[good] / count[good]
    if not np.allclose(np.percentile(values, [10, 90]), [metrics['p10'], metrics['p90']]):
        raise ValueError('批次评价区分块与求解器不一致，不能估计统计误差')
    return values


def _standard_errors(tiles, means):
    # The ratio of pooled percentiles is nonlinear. Recompute the ratio on
    # every delete-one estimate, never average the individual uniformities.
    n = len(means)
    if n < 2:
        return None, None
    avg_se = float(np.std(means, ddof=1) / math.sqrt(n))
    total = np.sum(tiles, axis=0)
    ratios = []
    for group in tiles:
        low, high = np.percentile(total - group, [10, 90])
        if high <= 0:
            return None, avg_se
        ratios.append(low / high)
    return float(np.std(ratios) * math.sqrt(n - 1)), avg_se


# Two-sided t 0.975 factors for 1..30 degrees of freedom. Beyond 30,
# the quantile expansion below avoids adding a SciPy dependency to RayLab.
_T975 = (0.,12.7062,4.30265,3.18245,2.77645,2.57058,2.44691,2.36462,2.306,
         2.26216,2.22814,2.20099,2.17881,2.16037,2.14479,2.13145,2.11991,
         2.10982,2.10092,2.09302,2.08596,2.07961,2.07387,2.06866,2.06390,
         2.05954,2.05553,2.05183,2.04841,2.04523,2.04227)


def _t95(df):
    if df <= 30:
        return _T975[df]
    z = 1.95996398454
    return (z + (z**3 + z) / (4*df) + (5*z**5 + 16*z**3 + 3*z) / (96*df**2)
            + (3*z**7 + 19*z**5 + 17*z**3 - 15*z) / (384*df**3))


def _interval(groups, m, u_se, rel):
    """Batch resampling captures percentile rank changes. Use no optical RNG state."""
    n = len(groups)
    out = dict(bootstrap_se=None, u_half95=None, u_low95=None, u_high95=None,
               mean_rel_half95=None, split_drift=None, split_half_gap=None)
    if n < 2:
        return out
    factor = _t95(n - 1)
    if rel is not None:
        out['mean_rel_half95'] = factor * rel
    if u_se is None or m['tiles'] < 2 or m['p10'] <= 0:
        return out
    values = np.asarray(groups)
    def ratio(x):
        a, b = np.percentile(x, [10,90], axis=-1)
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    # Compare the full result to disjoint halves. A large change can indicate
    # bias from sparse bins even when between-batch variance is small.
    halves = ratio(np.stack((values[::2].mean(0), values[1::2].mean(0))))
    if not np.isfinite(halves).all():
        return out
    u = m['uniformity']
    out['split_drift'] = abs(float(halves.mean()) - u)
    out['split_half_gap'] = abs(float(halves[0] - halves[1])) * .5
    rng = np.random.default_rng(0x524C + n)
    weights = rng.multinomial(n, np.full(n,1./n), size=384)
    # Chunk resampling so high-resolution face masks do not create 384 full images.
    chunk = max(1, min(len(weights), 1_000_000 // values.shape[1]))
    draws = np.concatenate([ratio(np.einsum('ij,jk->ik', weights[i:i+chunk], values))
                            for i in range(0,len(weights),chunk)])
    if not np.isfinite(draws).all():
        return out
    boot = float(draws.std(ddof=1))
    half = factor * max(u_se, boot)
    out.update(bootstrap_se=boot, u_half95=half, u_low95=max(0.,u-half), u_high95=min(1.,u+half))
    return out


def run_convergence(
    project,
    *,
    batch_rays=None,
    min_batches=4,
    max_batches=12,
    u_tol=0.01,
    mean_rel_tol=0.01,
    uncertainty='se',
    cancelled=None,
    on_row=None,
    simulate=None,
):
    """Merge equal-size independent batches. Tolerances use fractions, e.g. .01 = 1%."""
    from assembly import project_stats

    rays = _positive(project['rays'] if batch_rays is None else batch_rays, '每批光线数', 100_000_000)
    n = _positive(max_batches, '最大批次', 1000)
    minimum = _positive(min_batches, '最少批次', n)
    if minimum < 3 or not (0 < u_tol <= 1 and 0 < mean_rel_tol <= 1):
        raise ValueError('至少需要 3 批，两个容差都必须在 (0, 1] 内')
    if uncertainty not in ('se', 'interval95'):
        raise ValueError('未知统计误差口径')
    interval = uncertainty == 'interval95'
    if interval and minimum < 6:
        raise ValueError('使用约 95% 区间至少需要 6 批')
    lamps = [i for i, lamp in enumerate([project, *project.get('extra_sources', [])])
             if lamp.get('enabled', True) and any(lamp.get('mcd', [1]))]
    seeds = _seeds(project['seed'], n, rays, lamps or [0])
    study = dict(
        mode='convergence',
        uncertainty=uncertainty,
        project=deepcopy(project),
        batch_rays=rays,
        min_batches=minimum,
        max_batches=n,
        u_tol=float(u_tol),
        mean_rel_tol=float(mean_rel_tol),
        status='limit',
        rows=[],
        limitation=LIMITATION,
        criterion=('连续两批的 U 和亮度约 95% 半宽均达标，分半漂移与两半差值的一半不超过 U 目标，至少两块且 P10 为正。'
                   if interval else '达到最少批次且连续两次 U 标准误、平均亮度相对标准误均不超过容差，至少两块且 P10 为正。'),
    )
    solve = _solver(simulate, cancelled)
    total, mask = None, None
    groups, means = [], []
    streak = total_rays = 0
    original_backend = None
    for i, seed in enumerate(seeds, 1):
        if cancelled and cancelled():
            study['status'] = 'cancelled'
            break
        cfg = deepcopy(project)
        cfg.update(rays=rays, seed=seed)
        try:
            result = solve(cfg)
        except TraceCancelled:
            # Retain the previous complete pool; never normalize a partial batch.
            study['status'] = 'cancelled'
            break
        identity = (result.get('compute_backend',result['backend']), result.get('gpu_device'))
        if original_backend is None:
            original_backend = identity
        elif original_backend != identity:
            raise RuntimeError('批次之间计算后端或设备改变，已停止合并。请指定稳定的后端重算。')
        total_rays += int(result.get('total_rays',rays))
        image = np.asarray(result['luminance'], dtype=np.float64)
        if image.shape != (cfg['pixels'], cfg['pixels']) or not np.isfinite(image).all() or image.min() < 0:
            raise ArithmeticError('亮度矩阵尺寸不一致或包含无效值')
        total = image.copy() if total is None else np.add(total, image, out=total)
        pooled = total / i
        m, mask = project_stats(cfg, pooled, result.get('parts'))
        if not np.array_equal(mask, result['roi_mask']):
            raise ValueError('合并评价区与原仿真不一致，已停止计算')
        groups.append(_tile_values(image, mask, cfg['width'], result['metrics']))
        means.append(float(image[mask].mean()))
        u_se, mean_se = _standard_errors(groups, means)
        rel = mean_se / m['mean'] if mean_se is not None and m['mean'] > 0 else None
        interval_data = _interval(groups, m, u_se, rel)
        u_error = interval_data['u_half95'] if interval else u_se
        mean_error = interval_data['mean_rel_half95'] if interval else rel
        valid = (
            u_error is not None
            and mean_error is not None
            and u_error <= u_tol
            and mean_error <= mean_rel_tol
            and (not interval or max(interval_data['split_drift'], interval_data['split_half_gap']) <= u_tol)
            and m['p10'] > 0
            and m['tiles'] >= 2
        )
        streak = streak + 1 if valid else 0
        row = dict(
            batch=i,
            seed=seed,
            rays=rays,
            cumulative_rays=i * rays,
            cumulative_total_rays=total_rays,
            **interval_data,
            uniformity=m['uniformity'],
            mean=m['mean'],
            p10=m['p10'],
            p90=m['p90'],
            cv=m['cv'],
            batch_uniformity=float(result['metrics']['uniformity']),
            batch_mean=means[-1],
            u_se=u_se,
            mean_se=mean_se,
            mean_rel_se=rel,
            passes=bool(valid),
            converged=i >= minimum and streak >= 2,
            **_details(result),
        )
        del result, image
        study['rows'].append(row)
        if on_row:
            on_row(deepcopy(row))
        if cancelled and cancelled():
            study['status'] = 'cancelled'
            row['converged'] = False
            break
        if row['converged']:
            study['status'] = 'converged'
            break
    if study['rows']:
        study['luminance'] = pooled
    return study


def export_study(study, filename):
    """JSON stores the project's full settings and replayable rows, without image arrays."""
    path = Path(filename)
    if path.suffix.lower() == '.json':
        data = {k: v for k, v in study.items() if k != 'luminance'}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    elif path.suffix.lower() == '.csv':
        if not study['rows']:
            raise ValueError('当前无结果可导出')
        rows = []
        settings = {
            k: study[k]
            for k in (
                'mode',
                'status',
                'min_mean',
                'max_center_error',
                'u_tol',
                'mean_rel_tol',
                'uncertainty',
                'min_batches',
                'max_batches',
            )
            if k in study
        }
        for row in study['rows']:
            rec = {**row.get('params', {}), **{k: v for k, v in row.items() if k != 'params'}}
            if study['mode'] == 'scan':
                rec['best'] = row['index'] == study['best_index']
            rows.append({**settings, **rec})
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise ValueError('请选择 CSV 或 JSON 扩展名')
    return path
