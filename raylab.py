"""Headless RayLab interface. All commands produce one machine-readable envelope."""

import argparse
from pathlib import Path
import tempfile
import sys
from copy import deepcopy
import numpy as np

from raylab_ai import project as api
from raylab_ai import runner
from raylab_ai.study import study, prepare
from raylab_ai.geometry import faces


def inspect_file(path, part=None):
    if path.suffix.lower() in ('.npz', '.stp', '.step'):
        from step_loader import load_cache, load_step

        data = (load_cache if path.suffix.lower() == '.npz' else load_step)(path)
        if part is not None and not 0 <= part < len(data):
            raise ValueError('实体序号越界')
        rows = []
        for i, p in enumerate(data):
            row = dict(
                index=i, name=p['name'], volume_mm3=p['volume'], bbox_mm=p['bbox'], triangles=len(p['mesh'])
            )
            if i == part:
                row['faces'] = faces(p)
            rows.append(row)
        return dict(parts=rows, sha256=api.digest(path))
    cfg, spec, roles = api.source(path)
    api.apply(cfg, roles, spec.get('overrides', {}))
    cfg.update(spec.get('solver', {}))
    api.check(cfg)
    doc = api.summary(cfg, roles, part)
    if spec.get('geometry'):
        geo = spec['geometry']
        doc['geometry'] = dict(geo, step=Path(geo['step']).name)
        doc['face_reference'] = 'before_geometry'
    return doc


def create_raw(path, out):
    from assembly import import_project
    from step_loader import load_step, save_cache

    if path.suffix.lower() in ('.stp', '.step'):
        save_cache(out / 'model.npz', load_step(path))
    elif path.suffix.lower() == '.npz':
        import shutil

        shutil.copyfile(path, out / 'model.npz')
    else:
        raise ValueError('请选择 STEP、NPZ 或 JSON')
    cfg = import_project(out / 'model.npz')
    api.check(cfg)
    api.write(out / 'project.json', dict(cfg, cache='model.npz'))
    return dict(
        project=str(out / 'project.json'),
        parts=len(cfg['materials']),
        review_required=True,
        notice='导入模板须核对材料、光源位置和接收器后再用于设计',
    )


def compare(left, right):
    def load(p):
        p = api.checked(p)
        if p.is_file():
            if p.name != 'result.json':
                raise ValueError('需要结果目录或 result.json')
            p = p.parent
        d = runner.completed(p)
        if not d:
            raise ValueError('未找到完成的结果')
        c = api.open_flat(p / 'project.json')
        return p, d, c

    a, x, c = load(left)
    b, y, d = load(right)
    from camera_model import camera
    from light_sources import emitter_list

    for k in ('detector', 'axis', 'width', 'pixels', 'roi_mode', 'roi', 'angle'):
        if c.get(k) != d.get(k):
            raise ValueError('评价条件不同 ' + k)
    if camera(c) != camera(d):
        raise ValueError('相机条件不同')

    def lamp_signature(cfg):
        lamps = emitter_list(cfg)
        for lamp in lamps:
            for k in ('angle_csv', 'ray_csv'):
                if lamp.get(k):
                    lamp[k] = api.digest(lamp[k])
        return lamps

    if lamp_signature(c) != lamp_signature(d):
        raise ValueError('光源条件不同')
    m = x['summary']
    n = y['summary']
    with np.load(a / 'fields.npz', allow_pickle=False) as aa, np.load(
        b / 'fields.npz', allow_pickle=False
    ) as bb:
        mask = aa['roi_mask']
        if not np.array_equal(mask, bb['roi_mask']):
            raise ValueError('两个结果的评价区不一致')
        rmse = float(np.sqrt(np.mean((aa['luminance'][mask] - bb['luminance'][mask]) ** 2)))
    return dict(
        delta_u_pp=n['uniformity_pct'] - m['uniformity_pct'],
        delta_brightness_pct=(100 * n['mean_cd_m2'] / m['mean_cd_m2'] - 100 if m['mean_cd_m2'] else None),
        pixel_rmse_cd_m2=rmse,
        converged=all(z['status'] == 'converged' for z in (m, n)),
        left=m,
        right=n,
    )


def execute(
    command,
    *,
    path=None,
    out=None,
    part=None,
    other=None,
    changes=None,
    backend=None,
    max_new=None,
    progress=None,
    document=None
):
    if command == 'devices':
        import compute_device as devices

        cards, error = devices.inventory()
        return dict(gpu=cards, note=error, cpu_threads=devices.threads_available())
    if command == 'schema':
        return api.schema.effective_schema(other or 'recipe')
    path = api.checked(path)
    if command == 'inspect':
        return inspect_file(path, part)
    if command == 'compare':
        return compare(path, other)
    if command == 'draft':
        if path.suffix.lower() != '.json':
            raise ValueError('仅允许新建 JSON 文件')
        kind = 'task' if 'variables' in document else 'recipe' if 'extends' in document else 'project'
        api.schema.validate(document, kind)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('x', encoding='utf8') as f:
            f.write(api.encode(document, 2) + '\n')
        return dict(path=str(path), kind=kind, next='validate')
    if command == 'validate':
        if 'variables' in api.read(path):
            raw = api.read(path)
            mode = (
                'optimize'
                if any(k in raw for k in ('iterations', 'algorithm', 'search_seed', 'population'))
                else 'sweep'
            )
            task, base, spec, roles, _, _ = prepare(path, mode)
            with tempfile.TemporaryDirectory(dir=api.sandbox.get()) as tmp:
                api.compile_project(base, spec, roles, {}, Path(tmp) / 'check')
            return dict(valid=True, kind='task', variables=list(task['variables']), mode=mode)
        cfg, spec, roles = api.source(path)
        with tempfile.TemporaryDirectory(dir=api.sandbox.get()) as tmp:
            c, meta = api.compile_project(cfg, spec, roles, changes or {}, Path(tmp) / 'check')
            return dict(
                valid=True,
                geometry=meta['geometry'],
                max_total_rays=api.summary(c, roles)['max_total_rays'],
            )
    if out is None:
        raise ValueError('必须指定独立输出目录')
    out = api.checked(out)
    if command in ('sweep', 'optimize', 'resume'):
        mode = api.read(out / 'state.json')['mode'] if command == 'resume' else command
        if mode not in ('sweep', 'optimize'):
            raise ValueError('未知的任务模式')
        if max_new is not None and max_new <= 0:
            raise ValueError('max_new 应为正整数')
        return dict(
            output=str(out),
            **study(path, out, mode, resume=command == 'resume', max_new=max_new, progress=progress)
        )
    if command not in ('create', 'run'):
        raise ValueError('未知命令')
    if command == 'create' and path.suffix.lower() != '.json':
        if changes:
            raise ValueError('请在生成模板后再提供修改')
        out.mkdir(parents=True, exist_ok=False)
        return create_raw(path, out)
    base, spec, roles = api.source(path)
    if backend:
        spec = deepcopy(spec)
        spec.setdefault('solver', {}).update(backend=backend, strict_backend=backend != 'auto')
    out.mkdir(exist_ok=False, parents=True)
    cfg, info = api.compile_project(base, spec, roles, changes or {}, out)
    summary = dict(project=str(out / 'project.json'), geometry=info['geometry'])
    if command == 'run':
        result = runner.run(cfg, out, callback=progress)
        summary.update(result=str(out / 'result.json'), **result['summary'])
    return summary


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse_args(argv):
    cli = Parser(description='RayLab headless optical workbench')
    commands = cli.add_subparsers(dest='command', required=True)
    for cmd in (
        'inspect',
        'create',
        'validate',
        'run',
        'sweep',
        'optimize',
        'resume',
        'compare',
        'schema',
        'devices',
    ):
        sub = commands.add_parser(cmd)
        if cmd not in ('devices', 'schema'):
            sub.add_argument('path', type=Path)
        if cmd == 'schema':
            sub.add_argument('other', choices=list(api.schema.schemas))
        if cmd == 'compare':
            sub.add_argument('other', type=Path)
        if cmd == 'inspect':
            sub.add_argument('--part', type=int)
        if cmd in ('create', 'run', 'optimize', 'resume', 'sweep'):
            sub.add_argument('--out', type=Path, required=True)
        if cmd in ('sweep', 'optimize', 'resume'):
            sub.add_argument('--max-new', type=int)
        if cmd in ('create', 'validate', 'run'):
            sub.add_argument('--set', dest='assign', action='append', default=[], metavar='PARAM=JSON')
        if cmd == 'run':
            sub.add_argument('--backend', choices=api.schema.hardware['backend']['enum'])
        if cmd in ('run', 'sweep', 'optimize', 'resume'):
            sub.add_argument('--progress', action='store_true')
    args = vars(cli.parse_args(argv))
    if args.pop('progress', False):
        args['progress'] = lambda row: print(api.encode(row), file=sys.stderr, flush=True)
    edits = {}
    for value in args.pop('assign', []):
        key, sep, val = value.partition('=')
        if not key or not sep or key in edits:
            raise ValueError('参数格式为唯一的 PARAM=JSON')
        edits[key] = api.parse(val)
    if edits:
        args['changes'] = edits
    return args


def main(argv=None):
    try:
        data = execute(**parse_args(argv))
        print(api.encode(dict(ok=True, data=data)))
        return (
            3 if data.get('status') in ('limit', 'cancelled', 'unverified', 'no_feasible_candidate') else 0
        )
    except Exception as exc:
        print(api.encode(dict(ok=False, error=dict(type=type(exc).__name__, message=str(exc)))))
        return 2


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    sys.exit(main())
