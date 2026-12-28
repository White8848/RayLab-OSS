"""Adaptive F5 runs. Pool equal-size detector maps and fluxes, keep one preview."""

from time import perf_counter
import math

import numpy as np

from engineering_study import run_convergence, LIMITATION
from portable_trace import TraceCancelled
from transport_config import incident_faces

DEFAULTS = dict(
    auto_mode='fixed', auto_batch=500000, auto_min=8, auto_max=24, auto_uniformity=1.0, auto_brightness=1.0
)
STATUS = {'converged': '已收敛', 'limit': '达到上限，未收敛', 'cancelled': '已停止，部分结果'}
MAPS = ('grid', 'rgb', 'rgb_luminance', 'channel_budget', 'part_absorbed', 'source_budget')
PART_MAPS = ('part_incident', 'part_transmitted', 'part_reflected', 'part_surface_absorbed', 'part_unresolved')
RECEIVERS = ('receiver_flux', 'receiver_absorbed')
FLUXES = (
    'captured',
    'escaped',
    'absorbed',
    'truncated',
    'cone_flux',
    'reflected_flux',
    'scatter_flux',
    'direct_flux',
    'boundary_flux',
    'wall_flux',
)


def ray_budget(project, channels):
    """Describe the same sampling budget in the trace and source editors."""
    if project.get('auto_mode') != 'adaptive':
        return f"共 {project.get('rays', 1) * channels:,} 条光线"
    batch = project.get('auto_batch', DEFAULTS['auto_batch']) * channels
    minimum = project.get('auto_min', DEFAULTS['auto_min']) * batch
    maximum = project.get('auto_max', DEFAULTS['auto_max']) * batch
    return f'每批 {batch:,} 条\n最少 {minimum:,} 条  ·  最多 {maximum:,} 条'


def settings(project):
    values = {k: project.get(k, v) for k, v in DEFAULTS.items()}
    if values['auto_mode'] not in ('fixed', 'adaptive'):
        raise ValueError('无效的追迹模式')
    for k, lo, hi in [('auto_batch', 1, 100000000), ('auto_min', 6, 1000), ('auto_max', 6, 1000)]:
        if type(values[k]) is not int or not lo <= values[k] <= hi:
            raise ValueError('自动收敛的每批光线数或批次数无效')
    if values['auto_min'] > values['auto_max']:
        raise ValueError('自动收敛的最少批次不能大于最多批次')
    for k in ('auto_uniformity', 'auto_brightness'):
        if type(values[k]) not in (int, float) or not 0.0001 <= values[k] <= 100:
            raise ValueError('目标半宽应在 0.0001 至 100 之间')
    return dict(
        batch_rays=values['auto_batch'],
        min_batches=values['auto_min'],
        max_batches=values['auto_max'],
        u_tol=values['auto_uniformity'] / 100.0,
        mean_rel_tol=values['auto_brightness'] / 100.0,
        uncertainty='interval95',
    )


def summary(record):
    if record.get('p90') == 0:
        return "U — (P90=0) · 不确定性待估"
    if record['u_half95'] is None:
        return f"U {record['uniformity']:.2%} · 不确定性待估"
    return f"U {record['uniformity']:.2%} ± {100*record['u_half95']:.3f} 个百分点"


def _batch_fields(batch, project):
    """A detector tallies repeated hits independently of the global energy budget."""
    arrays = MAPS
    scalars = FLUXES
    if any(k in batch for k in PART_MAPS):
        if any(k not in batch or batch[k].shape != batch['part_absorbed'].shape for k in PART_MAPS):
            raise RuntimeError('零件通量记录缺失或尺寸不一致，不能合并批次')
        arrays += PART_MAPS
    faces = incident_faces(project)
    if len(faces) > 1 or 'incident_grids' in batch or 'incident_fluxes' in batch:
        rows = batch.get('incident_results', [])
        if (not faces or 'incident_grids' not in batch or 'incident_fluxes' not in batch
                or batch['incident_grids'].shape != (len(faces), *batch['grid'].shape)
                or batch['incident_fluxes'].shape != (len(faces),)
                or [(f['part'], f['id']) for f in rows] != [(f['part'], f['id']) for f in faces]):
            raise RuntimeError('入射照度面顺序或网格不一致，不能合并批次')
        # The legacy first-face fields alias these arrays and must not be added twice.
        arrays += ('incident_grids', 'incident_fluxes')
    elif 'incident_grid' in batch or 'incident_flux' in batch or faces:
        if ('incident_grid' not in batch or 'incident_flux' not in batch
                or batch['incident_grid'].shape != batch['grid'].shape):
            raise RuntimeError('入射面照度或通量记录不完整，不能合并批次')
        arrays += ('incident_grid',)
        scalars += ('incident_flux',)
    # The auxiliary screen has no material absorption channel.
    names = {face['name'] for face in project.get('watch_faces', [])}
    aux = project.get('aux_screen')
    receiving = names | ({aux['name']} if aux else set())
    tables = ()
    if receiving or any(k in batch for k in RECEIVERS):
        if (set(batch.get('receiver_flux', ())) != receiving
                or set(batch.get('receiver_absorbed', ())) != names
                or any(k not in batch for k in RECEIVERS)):
            raise RuntimeError('监测面或辅助屏名称不一致，不能合并批次')
        tables = RECEIVERS
    return arrays, scalars, tables


def replicate_seeds(project):
    """Repeat the published offsets where their ray-index blocks are disjoint."""
    from engineering_study import _seeds
    rays = (project.get('auto_batch', DEFAULTS['auto_batch']) if project.get('auto_mode') == 'adaptive'
            else project['rays'])
    lamps = [i for i, lamp in enumerate([project, *project.get('extra_sources', [])])
             if lamp.get('enabled', True) and any(lamp.get('mcd', [1]))] or [0]
    seeds = tuple((int(project['seed']) + offset) % 2**32 for offset in (0, 152, 78631))
    block = 1 << (rays - 1).bit_length()
    keys = {(((seed + i*0x85EBCA6B)*0x9E3779B9) & 0xFFFFFFFF)//block for seed in seeds for i in lamps}
    if len(keys) != len(lamps)*len(seeds):
        return tuple(_seeds(seeds[0], 3, rays, lamps))
    return seeds


def solve(project, *, cancelled=None, on_row=None, simulate=None, parts=None, seeds=None):
    """Run the selected desktop mode. Fixed-budget tools can still call assembly.simulate."""
    from assembly import simulate as single, get_parts, project_stats, finalize_incident

    start = perf_counter()
    if seeds is not None:
        seeds = tuple(seeds)
        if (not 2 <= len(seeds) <= 1000
                or any(type(s) != int or not 0 <= s < 2**32 for s in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError('复核需要 2 至 1000 个互异的 32 位无符号整数种子')
    fixed = project.get('auto_mode', 'fixed') == 'fixed' and seeds is None
    if cancelled and cancelled():
        return None
    if simulate is None:
        if not fixed and parts is None:
            parts = get_parts(project)

        def simulate(cfg):
            return single(cfg, parts, cancelled=cancelled)

    if fixed:
        try:
            return simulate(project)
        except TraceCancelled:
            return None
    options = settings(project)
    accumulator = None
    fields = None
    count = 0

    def collect(cfg):
        nonlocal accumulator, count, fields
        batch = simulate(cfg)
        arrays, scalars, tables = _batch_fields(batch, project)
        if accumulator is None:
            # Take private copies of additive fields; preview paths are from batch one.
            fields = arrays, scalars, tables
            accumulator = dict(batch)
            for k in (*arrays, *tables):
                accumulator[k] = batch[k].copy()
        else:
            if batch.get('compute_backend') != accumulator.get('compute_backend'):
                raise RuntimeError('不同计算后端的结果不能合并批次')
            if fields != (arrays, scalars, tables) or any(batch[k].shape != accumulator[k].shape for k in arrays):
                raise RuntimeError('接收面或零件记录发生变化，不能合并批次')
            surfaces = batch.get('incident_surfaces', [])
            original = accumulator.get('incident_surfaces', [])
            if len(surfaces) != len(original) or any(
                (a is None) != (b is None) or (a is not None and
                    (a.keys() != b.keys() or any(not np.array_equal(a[k], b[k]) for k in a)))
                for a, b in zip(surfaces, original)
            ):
                raise RuntimeError('接收面网格或面元划分发生变化，不能合并批次')
            if (
                batch['total_rays'] != accumulator['total_rays']
                or not np.array_equal(batch['channel_flux'], accumulator['channel_flux'])
                or not np.array_equal(batch['source_budget'][:, :3], accumulator['source_budget'][:, :3])
                or not np.array_equal(batch['roi_mask'], accumulator['roi_mask'])
            ):
                raise RuntimeError('光源、评价区或每批采样量发生变化，不能合并批次')
            for k in arrays:
                if k == 'source_budget':
                    accumulator[k][:, 3:] += batch[k][:, 3:]
                else:
                    accumulator[k] += batch[k]
            for k in scalars:
                accumulator[k] += batch[k]
            for k in tables:
                for name, value in batch[k].items():
                    accumulator[k][name] += value
        count += 1
        return batch

    if seeds is None:
        study = run_convergence(project, simulate=collect, on_row=on_row, cancelled=cancelled, **options)
    else:
        # Fixed independent replications have no adaptive stopping criterion.
        rows = []
        for seed in seeds:
            if cancelled and cancelled():
                return None
            rays = options['batch_rays'] if project.get('auto_mode') == 'adaptive' else project['rays']
            try:
                result = collect(dict(project, seed=seed, rays=rays, auto_mode='fixed'))
            except TraceCancelled:
                return None
            if count == 1:
                pooled = result['luminance'].copy()
            else:
                pooled += result['luminance']
            row = dict(batch=count, seed=seed, rays=result['total_rays'],
                       backend=result['backend'], mean=result['metrics']['mean'],
                       uniformity=result['metrics']['uniformity'],
                       uniformity_valid=result['metrics'].get('uniformity_valid', True),
                       incident_flux=result.get('incident_flux'),
                       incident_uniformity=result.get('incident_metrics',{}).get('uniformity'),
                       incident_uniformity_valid=result.get('incident_metrics',{}).get('uniformity_valid'),
                       truncated=result['truncated'])
            rows.append(row)
            if on_row:
                on_row(row)
        if cancelled and cancelled():
            return None
        study = {'luminance': pooled / count}
    if not count:
        return None
    output = accumulator
    arrays, scalars, tables = fields
    for k in arrays:
        if k == 'source_budget':
            output[k][:, 3:] /= count
        else:
            output[k] /= count
    for k in scalars:
        output[k] /= count
    for k in tables:
        for name, total in output[k].items():
            if not math.isfinite(total) or total < 0.:
                raise ArithmeticError(f'{name} 监测通量无效')
            output[k][name] = total / count
    for name, absorbed in output.get('receiver_absorbed', {}).items():
        if absorbed > output['receiver_flux'][name] + max(1.e-12, 1.e-8 * output['emitted']):
            raise ArithmeticError(f'{name} 监测面吸收量超过入射量')
    image = output['luminance'] = study.pop('luminance')
    notes = []
    metrics, mask = project_stats(project, image, output['parts'], notes=notes)
    area = (project['width'] / project['pixels'] / 1000) ** 2
    if 'incident_grids' in output:
        finalize_incident(project, output, mask)
    for prefix, key, flux in [('exit', 'grid', 'captured'), ('incident', 'incident_grid', 'incident_flux')]:
        if key == 'incident_grid' and 'incident_grids' in output:
            continue
        if key not in output:
            continue
        grid = output[key]
        if not np.isfinite(grid).all() or grid.min() < 0 or not math.isclose(
            float(grid.sum() * area), output[flux], rel_tol=1.e-8, abs_tol=1.e-12
        ):
            raise ArithmeticError('合并照度网格与独立积分通量不一致')
        # Percentiles and uniformity are nonlinear. Recompute them on the pooled grid.
        output[prefix + '_metrics'] = project_stats(project, grid, output['parts'])[0]
    if 'part_incident' in output:
        tolerance = max(1.e-12, 1.e-8 * output['emitted'])
        accounted = sum(output[k] for k in PART_MAPS[1:])
        if (not np.allclose(output['part_incident'], accounted, rtol=1.e-8, atol=tolerance)
                or output['part_unresolved'].sum() > output['truncated'] + tolerance):
            raise ArithmeticError('合并零件入射、反射、透射、表面吸收与未解算量不一致')
    metrics.update(
        roi_flux=float(output['grid'][mask].sum() * area), efficiency=output['captured'] / output['emitted']
    )
    balance = sum(output[k] for k in ('captured', 'escaped', 'absorbed', 'truncated'))
    if not (
        math.isclose(balance, output['emitted'], rel_tol=1.0e-8, abs_tol=1.0e-12)
        and np.allclose(output['rgb_luminance'].sum(axis=0), image, rtol=1.0e-9, atol=1.0e-12)
        and np.allclose(
            output['source_budget'][:, 3:].sum(axis=1),
            output['source_budget'][:, 2],
            rtol=1.0e-8,
            atol=1.0e-12,
        )
        and np.allclose(
            output['channel_budget'].sum(axis=1), output['channel_flux'], rtol=1.0e-8, atol=1.0e-12
        )
        and np.isclose(output['part_absorbed'].sum(), output['absorbed'], rtol=1.0e-8, atol=1.0e-12)
    ):
        raise ArithmeticError('自动收敛的合并光通量或亮度复核失败')
    if output['truncated'] / output['emitted'] > 0.001:
        notes.append('未解算占比超过 0.1%，请检查交互上限与实体接触。')
    if output['boundary_flux'] / output['emitted'] > 0.0001:
        notes.append('检测到介质边界丢失或相交，请检查网格和装配。')
    if not metrics['mean']:
        notes.append('评价区未收到视锥内光线。')
    elif (image[mask] == 0).mean() > 0.05:
        notes.append('合并图仍有较多暗像素，请检查采样量与接收器。')
    if seeds is not None:
        output.update(metrics=metrics, repeat_batches=rows, total_rays=count * output['total_rays'],
                      seconds=perf_counter() - start, warning=' '.join(notes))
        return output
    last = study['rows'][-1]
    if study['status'] != 'converged':
        notes.append(STATUS[study['status']] + '，未确认达到目标误差。')
    study.pop('project')
    study.update(
        batches=count,
        total_rays=last['cumulative_total_rays'],
        rays_per_channel=last['cumulative_rays'],
        preview_seed=study['rows'][0]['seed'],
        confidence=0.95,
        interval_note='名义 95% 近似区间，逐批检查不保证停止时覆盖率。' + LIMITATION,
    )
    for key in (
        'u_se',
        'bootstrap_se',
        'u_half95',
        'u_low95',
        'u_high95',
        'mean_rel_half95',
        'split_drift',
        'split_half_gap',
    ):
        metrics[key] = last[key]
    output.update(
        metrics=metrics,
        convergence=study,
        total_rays=study['total_rays'],
        seconds=perf_counter() - start,
        warning=' '.join(notes),
    )
    return output
