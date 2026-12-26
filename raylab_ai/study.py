"""Finite, reproducible jobs. Independent verification does not reuse screen photons."""

import itertools
import math
import hashlib
import random
import shutil
import os
from copy import deepcopy
from pathlib import Path
import numpy as np
from . import schema
from .project import (
    ROOT,
    read,
    checked,
    ref,
    source,
    write,
    encode,
    check,
    fingerprint,
    digest,
    compile_project,
    open_flat,
    catalog,
    refs,
)
from .runner import run, completed, table
from engineering_study import _seeds
from adaptive_trace import settings


def prepare(path, mode):
    path = checked(path)
    task = read(path)
    schema.validate(task, 'task')
    project = ref(path.parent, task['project'])
    base, spec, roles = source(project)
    bounds = task['variables']
    grid = mode == 'sweep'
    if grid and any(k in task for k in ('algorithm', 'iterations', 'population', 'search_seed')):
        raise ValueError('sweep 仅接受离散取值，迭代任务请使用 optimize')
    if not grid and 'verification' not in task:
        raise ValueError('优化必须定义独立验证种子 verification.seeds')
    if grid and math.prod(map(len, bounds.values())) > 10000:
        raise ValueError('单次扫描最多 10000 组')
    seen = set()
    book = catalog(base, roles)
    geo = spec.get('geometry', {})
    if task.get('algorithm') == 'sculpt':
        from .sculpt import expand

        if any(
            k.startswith('geometry.') or k not in book or (book[k]['path'][0] not in ('materials', '@face'))
            for k in bounds
        ):
            raise ValueError('sculpt 的显式变量应为材料或出光面属性')
        if task.get('preview_rays', 0) > task['screen_rays']:
            raise ValueError('预览光线数不得超过正式筛选')
        expand(task, spec)
    elif any(k in task for k in ('sculpt_span_mm', 'preview_rays', 'preview_factor')):
        raise ValueError('预览和控制网范围仅适用于 sculpt')
    for k, vs in bounds.items():
        if len(set(vs)) != len(vs) or (not grid and (len(vs) != 2 or vs[0] >= vs[1])):
            raise ValueError(f'{k} 取值重复或不是有效上下界')
        if k.startswith('geometry.'):
            field = k.split('.', 1)[1]
            from .freeform import variable

            if geo and variable(geo, field, vs):
                continue
            if not geo or field not in (
                'height_mm',
                'radius_mm',
                'flat_fraction',
                'power',
                'length_mm',
                'pitch_mm',
                'x_mm',
                'y_mm',
                'z_mm',
            ):
                raise ValueError('不支持的几何变量 ' + k)
            if (
                field in ('power', 'flat_fraction', 'length_mm')
                and geo.get('shape', 'frustum')
                != {'power': 'asphere', 'flat_fraction': 'frustum', 'length_mm': 'prism'}[field]
            ):
                raise ValueError('几何参数与形状不匹配 ' + k)
            if field == 'pitch_mm' and geo.get('rows', 1) * geo.get('columns', 1) < 2:
                raise ValueError('单个特征不适用阵列间距')
        elif k not in book:
            raise ValueError('找不到扫描字段 ' + k)
        else:
            item = book[k]
            name = tuple(item['path'])
            if name in seen:
                raise ValueError('多个变量指向同一属性 ' + k)
            seen.add(name)
            if min(vs) < item['lower'] or max(vs) > item['upper']:
                raise ValueError('变量越界 ' + k)
    cons = task.get('constraints', {})
    if 'min_wall_thickness_mm' in cons:
        if not geo:
            raise ValueError('需要几何配方才能检查壁厚')
        geo['min_wall_mm'] = max(geo.get('min_wall_mm', 0.4), cons['min_wall_thickness_mm'])
        if geo['thickness_mm'] < cons['min_wall_thickness_mm']:
            raise ValueError('基础厚度小于指定下限')
    v = deepcopy(task.get('verification', {}))
    seeds = v.pop('seeds', [])
    if v.get('auto_mode', 'adaptive') != 'adaptive':
        raise ValueError('独立复核必须开启自动收敛')
    v['auto_mode'] = 'adaptive'
    opt = settings({**base, **spec.get('solver', {}), **v})
    # Check actual XOR blocks, including different batch sizes and extra emitters.
    from .project import apply

    probe = deepcopy(base)
    apply(probe, roles, spec.get('overrides', {}))
    probe.update(spec.get('solver', {}))
    check(probe)
    lamps = [
        i
        for i, lamp in enumerate([probe, *probe.get('extra_sources', [])])
        if lamp.get('enabled', True) and any(lamp['mcd'])
    ]
    ranges = []
    for root, count, rays in [(task['seed'], 1, task['screen_rays'])] + [
        (s, opt['max_batches'], opt['batch_rays']) for s in seeds
    ]:
        block = 1 << (rays - 1).bit_length()
        for seed in _seeds(root, count, rays, lamps):
            for lamp in lamps:
                a = (((seed + lamp * 0x85EBCA6B) * 0x9E3779B9) & 0xFFFFFFFF) // block * block
                ranges.append((a, a + block))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError('初筛与验证种子的随机流区间重复，请更换种子')
    return task, base, spec, roles, seeds, v


def bayesian_batch(task, history, rng):
    """GP upper-confidence bound on standardized feasible scores, with batch repulsion."""
    variables = task['variables']
    pop = task.get('population', 8)
    lo, hi = np.asarray(list(variables.values()), float).T

    def normalized(rows):
        return (np.asarray([[r['params'][k] for k in variables] for r in rows]) - lo) / (hi - lo)

    valid = sorted([r for r in history if r['feasible']], key=lambda r: r['score'], reverse=True)
    # Cap the cubic solve. Keep leaders and sample the remaining feasible region.
    if len(valid) > 192:
        valid = valid[:96] + rng.sample(valid[96:], 96)
    x = normalized(valid)
    y = np.array([r['score'] for r in valid])
    y = (y - y.mean()) / max(float(y.std()), 1.0e-9)
    gen = np.random.default_rng(rng.getrandbits(63))
    candidates = gen.random((max(640, 8 * pop), len(lo)))
    local = len(candidates) // 2
    centers = x[gen.integers(0, min(len(x), 3), size=local)]
    candidates[:local] = 1.0 - np.abs((centers + gen.normal(0, 0.125, size=centers.shape)) % 2.0 - 1.0)

    def kernel(a, b):
        d2 = np.sum(a * a, 1)[:, None] + np.sum(b * b, 1) - 2 * a @ b.T
        return np.exp(-np.maximum(0, d2) / (2 * 0.32**2))

    gram = kernel(x, x) + 0.035 * np.eye(len(x))
    L = np.linalg.cholesky(gram)
    A = np.linalg.solve(L, kernel(x, candidates))
    mean = np.linalg.solve(L, y) @ A
    sigma = np.sqrt(np.maximum(0, 1 - (A * A).sum(axis=0)))
    acq = mean + 1.6 * sigma
    # Avoid repeating points already sampled, including infeasible geometries.
    past = normalized(history[-256:])
    acq -= 3.0 * (kernel(past, candidates).max(0) ** 6)
    for _ in range(pop):
        index = int(acq.argmax())
        v = candidates[index]
        yield {k: float(t) for k, t in zip(variables, lo + v * (hi - lo))}
        acq -= 4.0 * np.exp(-np.sum((candidates - v) ** 2, axis=1) / 0.055)
        acq[index] = -np.inf


def proposals(task, index, records):
    bounds = task['variables']
    pop = task.get('population', 8)
    rng = random.Random(task.get('search_seed', 42) + index)
    prev = sorted([r for r in records if r.get('feasible')], key=lambda r: r['score'], reverse=True)
    if task.get('algorithm') == 'bayes' and len(prev) >= 2:
        yield from bayesian_batch(task, list(records), rng)
        return
    latin = []
    for key in bounds:
        ranks = list(range(pop))
        rng.shuffle(ranks)
        latin.append(ranks)
    for i in range(pop):
        local = index and prev and i % 4 != 3
        row = {}
        for j, (k, (lo, hi)) in enumerate(bounds.items()):
            if local:
                center = prev[i % min(3, len(prev))]['params'][k]
                val = center + rng.gauss(0, (hi - lo) * 0.22 / (index**0.6))
                val = lo + (hi - lo) - abs((val - lo) % (2 * (hi - lo)) - (hi - lo))
            else:
                val = lo + (hi - lo) * (latin[j][i] + rng.random()) / pop
            row[k] = round(val, 7)
        yield row


def score(doc, task, verified=False):
    s, m, d = doc['summary'], doc['metrics'], doc['diagnostics']
    cons = task.get('constraints', {})
    safe = verified and s['u_half95_pp'] is not None and s['brightness_half95_pct'] is not None
    u = m['uniformity'] - (s['u_half95_pp'] / 100 if safe else 0)
    b = m['mean'] * (1 - (s['brightness_half95_pct'] / 100 if safe else 0))
    ratio = m['center'] / m['edge'] if m['edge'] else None
    cap = cons.get('max_center_error', 0)
    reasons = []
    if b < cons.get('min_brightness_cd_m2', 0):
        reasons.append('brightness')
    if m['efficiency'] < cons.get('min_efficiency', 0):
        reasons.append('efficiency')
    if cap and (ratio is None or abs(ratio - 1) > cap):
        reasons.append('center_edge')
    if m['mean'] <= 0 or m['p10'] <= 0:
        reasons.append('insufficient_signal')
    if d['geometry_warning'] or d['truncated_fraction'] > 0.001:
        reasons.append('transport_warning')
    if verified and (not safe or s['status'] != 'converged'):
        reasons.append('not_converged')
    return dict(
        feasible=not reasons,
        reasons=reasons,
        score=float(b if task.get('objective') == 'maximize_brightness' else u),
        lower_mean_cd_m2=b,
        lower_u_pct=100 * u,
        **s,
    )


def pareto(rows):
    valid = [r for r in rows if r['feasible']]
    return [
        a['id']
        for a in valid
        if not any(
            b['mean_cd_m2'] >= a['mean_cd_m2']
            and b['uniformity_pct'] >= a['uniformity_pct']
            and (b['mean_cd_m2'] > a['mean_cd_m2'] or b['uniformity_pct'] > a['uniformity_pct'])
            for b in valid
        )
    ]


def _save_project(cfg, out, standalone=False):
    doc = deepcopy(cfg)
    for i, (node, k) in enumerate(refs(doc)):
        src = checked(node[k])
        if standalone:
            name = 'model.npz' if k == 'cache' else f'input-{i}{src.suffix}'
            shutil.copyfile(src, out / name)
            node[k] = name
        else:
            node[k] = os.path.relpath(src, out)
    write(out / 'project.json', doc)


def study(path, out, mode, *, resume=False, max_new=None, progress=None):
    task, base, spec, roles, seeds, verify = prepare(path, mode)
    out = checked(out)
    cfg_digest = fingerprint(base, spec)
    # Reject a replay with edited configs, solver code or native programs.
    files = [*sorted((ROOT / 'raylab_ai').glob('*.py'))] + [
        ROOT / x
        for x in (
            'assembly.py',
            'assembly_gpu.py',
            'metal_backend.py',
            'engineering_study.py',
            'adaptive_trace.py',
            'portable_trace.py',
            'transport_config.py',
            'surface_receiver.py',
            'surface_tools.py',
            'step_loader.py',
            'light_sources.py',
            'camera_model.py',
            'compute_device.py',
            'sight_roi.py',
        )
    ]
    for extension in ('*.ptx', '*.dll', '*.dylib', '*.metallib', 'raylab.metal'):
        files += sorted((ROOT / 'native').glob(extension))
    revision = hashlib.sha256(
        ''.join(hashlib.sha256(f.read_bytes()).hexdigest() for f in files).encode()
    ).hexdigest()
    signature = hashlib.sha256(encode([mode, task, cfg_digest, revision]).encode()).hexdigest()
    if resume:
        state = read(out / 'state.json')
        if state['signature'] != signature:
            raise ValueError('任务、输入或求解器已变更，拒绝复用旧批次')
    else:
        out.mkdir(exist_ok=False, parents=True)
        state = dict(
            mode=mode,
            signature=signature,
            status='running',
            completed={},
            source_sha256=cfg_digest,
            revision=revision,
        )
        write(out / 'state.json', state)
    screen = []
    cache = {}
    new = 0

    class Pause(Exception):
        pass

    def job(key, create):
        nonlocal new
        if key in state['completed']:
            info = state['completed'][key]
            if 'rejected' not in info:
                d = out / info['path']
                if not checked(d).is_relative_to(out) or digest(d / 'result.json') != info['hash']:
                    raise ValueError('任务记录校验失败')
                doc = completed(d)
                return doc, d
            return info, None
        if max_new is not None and new >= max_new:
            raise Pause
        dest = out / key
        # An interruption may leave an incomplete directory. Never resume inside it.
        if dest.exists():
            import uuid

            dest = out / (key + '-' + uuid.uuid4().hex[:10])
        dest.mkdir()
        value = create(dest)
        new += 1
        if 'rejected' in value:
            state['completed'][key] = value
            write(dest / 'rejected.json', value)
        else:
            state['completed'][key] = dict(path=dest.name, hash=digest(dest / 'result.json'))
        state['status'] = 'running'
        write(out / 'state.json', state)
        write(out / 'summary.json', dict(status='running', completed=len(state['completed']), last=key))
        if progress:
            progress(dict(job=key, **value.get('summary', value)))
        return value, dest

    def hardware(cfg):
        if 'backend' in task:
            cfg.update(backend=task['backend'], strict_backend=task['backend'] != 'auto')

    def screening(dest, params):
        try:
            cfg, meta = compile_project(base, spec, roles, params, dest, mesh_store=cache)
        except ValueError as exc:
            return dict(rejected=str(exc))
        cfg.update(auto_mode='fixed', rays=task['screen_rays'], seed=task['seed'])
        hardware(cfg)
        _save_project(cfg, dest)
        meta['project_sha256'] = digest(dest / 'project.json')
        write(dest / 'build.json', meta)
        return run(cfg, dest, full=False)

    def report(status, **extra):
        state['status'] = status
        write(out / 'state.json', state)
        table(
            out / 'candidates.csv',
            [{**{k: v for k, v in a.items() if k != 'params'}, **a['params']} for a in screen],
        )
        doc = dict(
            status=status,
            mode=mode,
            completed=len(state['completed']),
            screened=len(screen),
            feasible=sum(r['feasible'] for r in screen),
            pareto_ids=pareto(screen),
            **extra,
        )
        write(out / 'summary.json', doc)
        return doc

    try:
        for generation in range(1 if mode == 'sweep' else task.get('iterations', 2)):
            if mode == 'sweep':
                points = (
                    dict(zip(task['variables'], p)) for p in itertools.product(*task['variables'].values())
                )
            elif task.get('algorithm') == 'sculpt':
                from .sculpt import shortlist

                if max_new is not None and new >= max_new:
                    raise Pause
                points = shortlist(out, state, task, base, spec, roles, generation, screen, cache)
            else:
                points = proposals(task, generation, screen)
            for point in points:
                key = f'trial-{len(screen)+1:04d}'
                doc, d = job(key, lambda dest: screening(dest, point))
                row = dict(id=key, generation=generation + 1, params=point)
                if 'rejected' in doc:
                    row.update(feasible=False, reasons=[doc['rejected']])
                else:
                    row.update(path=d.name, **score(doc, task))
                screen.append(row)
                write(
                    out / 'summary.json',
                    dict(status='running', completed=len(state['completed']), screened=len(screen)),
                )
        valid = sorted([r for r in screen if r['feasible']], key=lambda r: r['score'], reverse=True)
        if not valid:
            return report('no_feasible_candidate')
        if len({r['backend'] for r in screen if 'backend' in r}) > 1:
            raise ValueError('筛选时后端发生变化，需指定稳定的计算后端')
        if not seeds:
            return report('screened', candidate=valid[0], project=valid[0]['path'] + '/project.json')
        finalists = valid[: task.get('finalists', 2)]
        groups = []
        for entry in [dict(id='baseline', params={}), *finalists]:
            key = entry['id']
            c = deepcopy(base) if key == 'baseline' else open_flat(out / entry['path'] / 'project.json')
            c.update(
                {
                    k: v
                    for k, v in spec.get('solver', {}).items()
                    if k in schema.adaptive or k in schema.hardware
                }
            )
            c.update(verify)
            hardware(c)
            rows = []
            for seed in seeds:
                c['seed'] = seed

                def verify_case(dest):
                    _save_project(c, dest)
                    return run(c, dest)

                doc, d = job(f'{key}-verify-{seed}', verify_case)
                rows.append(dict(path=d.name, **score(doc, task, True)))
            groups.append(
                dict(
                    id=key,
                    params=entry['params'],
                    runs=rows,
                    feasible=all(r['feasible'] for r in rows),
                    score=min(r['score'] for r in rows),
                    mean_u_pct=float(np.mean([r['uniformity_pct'] for r in rows])),
                    mean_cd_m2=float(np.mean([r['mean_cd_m2'] for r in rows])),
                    spread_pp=float(np.ptp([r['uniformity_pct'] for r in rows])),
                )
            )
        write(out / 'verification.json', groups)
        if len({r['backend'] for g in groups for r in g['runs']}) > 1:
            raise ValueError('验证时实际后端发生变化')
        eligible = [g for g in groups[1:] if g['feasible']]
        if not eligible:
            return report('unverified', verification=groups)
        best = max(eligible, key=lambda g: g['score'])
        origin = groups[0]
        if origin['feasible'] and origin['score'] >= best['score']:
            best = origin
        folder = out / 'best'
        if not folder.exists():
            import tempfile

            temp = Path(tempfile.mkdtemp(dir=out, prefix='export-'))
            chosen = open_flat(out / best['runs'][0]['path'] / 'project.json')
            _save_project(chosen, temp, True)
            if best['id'] != 'baseline':
                win = next(r for r in finalists if r['id'] == best['id'])
                src = out / win['path']
                if (src / 'cover.step').exists():
                    shutil.copyfile(src / 'cover.step', temp / 'cover.step')
                meta = read(src / 'build.json')
                meta.update(project_sha256=digest(temp / 'project.json'))
                write(temp / 'build.json', meta)
            check(open_flat(temp / 'project.json'))
            write(
                temp / 'selection.json',
                dict(
                    signature=signature,
                    id=best['id'],
                    params=best['params'],
                    files={p.name: digest(p) for p in temp.iterdir()},
                ),
            )
            temp.rename(folder)
        sel = read(folder / 'selection.json')
        if (
            sel['signature'] != signature
            or sel['id'] != best['id']
            or any(digest(folder / k) != v for k, v in sel['files'].items())
        ):
            raise ValueError('最优方案目录已更改')
        return report(
            'verified',
            project='best/project.json',
            selected=best['id'],
            params=best['params'],
            mean_u_pct=best['mean_u_pct'],
            mean_cd_m2=best['mean_cd_m2'],
            spread_pp=best['spread_pp'],
            baseline_mean_u_pct=origin['mean_u_pct'],
            baseline_mean_cd_m2=origin['mean_cd_m2'],
            delta_u_pp=best['mean_u_pct'] - origin['mean_u_pct'],
            verification='verification.json',
        )
    except Pause:
        return report('paused')
    except KeyboardInterrupt:
        report('interrupted')
        raise
