"""Project I/O and strict, typed edits shared by the CLI, MCP and GUI."""

import json
import os
import shutil
import tempfile
import hashlib
from pathlib import Path
from contextvars import ContextVar
from copy import deepcopy

import numpy as np
from . import schema

ROOT = Path(__file__).resolve().parents[1]
sandbox = ContextVar('raylab_project_root', default=None)


def checked(file):
    path = Path(file).resolve()
    root = sandbox.get()
    if root and not path.is_relative_to(root):
        raise ValueError('路径超出指定工作区')
    return path


def ref(parent, name):
    if sandbox.get() and (
        Path(name).is_absolute() or Path(name).drive or name.startswith(('\\', '/')) or ':' in name
    ):
        raise ValueError('MCP 只接受工作区内相对路径')
    return checked(parent / name)


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError('JSON 键重复 ' + k)
        obj[k] = v
    return obj


def parse(text):
    def reject(v):
        raise ValueError('JSON 含无效数值 ' + v)

    return json.loads(text, object_pairs_hook=_unique, parse_constant=reject)


def read(path):
    path = checked(path)
    if path.suffix.lower() != '.json':
        raise ValueError('请选择 JSON 工程或任务')
    data = parse(path.read_text('utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('顶层应为 JSON 对象')
    return data


def encode(doc, indent=None):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(str(type(v)))

    return json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=indent, default=convert)


def write(path, obj):
    path = checked(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    data = encode(obj, 2) + '\n'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf8') as f:
        f.write(data)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def digest(path):
    return hashlib.sha256(checked(path).read_bytes()).hexdigest()


def refs(cfg):
    yield cfg, 'cache'
    if cfg.get('lt_reference', {}).get('path'):
        yield cfg['lt_reference'], 'path'
    for lamp in (cfg, *cfg.get('extra_sources', [])):
        for key in ('angle_csv', 'ray_csv'):
            if lamp.get(key):
                yield lamp, key


def open_flat(file, *, desktop=False):
    path = checked(file)
    cfg = read(path)
    if 'extends' in cfg:
        raise ValueError('这是增量配方，请先用 raylab create 或 run 生成 project.json')
    schema.validate(cfg, 'project')
    cfg.pop('$schema', None)
    for node, key in refs(cfg):
        p = ref(path.parent, node[key])
        if key == 'path' and desktop and not p.is_file():
            node[key] = str(p)
            continue
        if not p.is_file():
            raise ValueError('工程依赖不存在 ' + str(p))
        if key == 'cache' and p.suffix.lower() != '.npz':
            raise ValueError('cache 必须是 NPZ 装配')
        node[key] = str(p)
    if desktop:
        for key in schema.hardware:
            cfg.pop(key, None)
    return cfg


def check(cfg, parts=None):
    import assembly, adaptive_trace, compute_device

    schema.validate(cfg, 'project')
    if parts is None:
        parts = assembly.get_parts(cfg)
    if [p['name'] for p in parts] != [m['name'] for m in cfg['materials']]:
        raise ValueError('材料名与网格实体名称或顺序不一致')
    assembly.validate(cfg, parts)
    adaptive_trace.settings(cfg)
    compute_device.options(cfg)
    if cfg.get('auto_mode') == 'adaptive':
        from engineering_study import _seeds

        a = adaptive_trace.settings(cfg)
        idx = [
            i
            for i, l in enumerate([cfg, *cfg.get('extra_sources', [])])
            if l.get('enabled', True) and any(l['mcd'])
        ]
        _seeds(cfg['seed'], a['max_batches'], a['batch_rays'], idx)
    return parts


def bind(cfg, roles):
    names = [m['name'] for m in cfg['materials']]
    bound = {}
    for key, value in roles.items():
        if not key.isidentifier() or key in ('materials', 'geometry', 'camera', 'extra_sources'):
            raise ValueError('零件角色无效 ' + key)
        if type(value) == int and 0 <= value < len(names):
            bound[key] = value
        elif isinstance(value, str) and names.count(value) == 1:
            bound[key] = names.index(value)
        else:
            raise ValueError(f'角色 {key} 未唯一匹配零件 {value}')
    return bound


def catalog(cfg, roles):
    from engineering_study import parameters

    items = parameters(cfg)
    by_path = {tuple(item['path']): item for item in items.values()}
    for path, item in list(by_path.items()):
        items['.'.join(map(str, path))] = item
    for label, i in roles.items():
        for path, item in by_path.items():
            if path[:2] == ('materials', i):
                items[label + '.' + '.'.join(map(str, path[2:]))] = item
                if path[-1] == 'rho' and len(path) == 3:
                    items[label + '.reflectance'] = item
        if cfg.get('roi_mode') == 'face' and cfg['roi_face']['part'] == i:
            items[label + '.outer.roughness'] = dict(
                path=['@face', i], lower=0, upper=45, title='评价面 RMS °'
            )
    return items


def apply(cfg, roles, overrides):
    from engineering_study import _set

    items = catalog(cfg, roles)
    seen = set()
    for key, value in overrides.items():
        if key in items:
            item = items[key]
            path = tuple(item['path'])
            if type(value) not in (int, float) or not item['lower'] <= value <= item['upper']:
                raise ValueError(f"{key} 须在 {item['lower']} 至 {item['upper']} 之间")
        elif key in {
            'source',
            'detector',
            'mcd',
            'pixels',
            'max_bounces',
            'cutoff',
            'azimuth',
            'led_size',
            'width',
            'roi',
            'axis',
            'enabled',
        }:
            path = (key,)
        else:
            raise ValueError('未知、无效或已被覆盖的参数 ' + key + '，请使用 inspect 查询')
        if path in seen:
            raise ValueError('同一参数重复设置 ' + key)
        seen.add(path)
        if path[0] == '@face':
            rules = cfg['materials'][path[1]].setdefault('surfaces', [])
            sel = dict(type='cad', id=cfg['roi_face']['id'])
            matches = [r for r in rules if r['selector'] == sel]
            if matches:
                if matches[-1] is not rules[-1] or matches[-1]['mode'] != 'interface':
                    raise ValueError('该面已有涂层或后续覆盖，请显式编辑表面规则')
                matches[-1]['roughness'] = value
            else:
                rules.append(dict(selector=sel, mode='interface', name='AI · 出光面', roughness=value))
        else:
            _set(cfg, path, value)


def source(file):
    path = checked(file)
    data = read(path)
    if 'extends' in data:
        schema.validate(data, 'recipe')
        base = ref(path.parent, data['extends'])
        cfg = open_flat(base)
        spec = deepcopy(data)
        if 'geometry' in spec:
            step = ref(path.parent, spec['geometry']['step'])
            if step.suffix.lower() not in ('.step', '.stp') or not step.is_file():
                raise ValueError('改型需要有效 STEP 文件')
            spec['geometry']['step'] = str(step)
    else:
        cfg = open_flat(path)
        spec = {}
    check(cfg)
    roles = bind(cfg, spec.get('roles', {}))
    return cfg, spec, roles


def fingerprint(cfg, spec):
    clone = deepcopy(cfg)
    for node, k in refs(clone):
        node[k] = digest(node[k])
    template = deepcopy(spec)
    if 'geometry' in template:
        template['geometry']['step'] = digest(template['geometry']['step'])
    return hashlib.sha256(encode([clone, template]).encode()).hexdigest()


def compile_project(base, spec, roles, changes, directory, *, mesh_store=None):
    """Always materialize into a fresh directory. The original files remain immutable."""
    from step_loader import save_cache
    from .geometry import edit

    cfg = deepcopy(base)
    geo = deepcopy(spec.get('geometry'))
    user = dict(spec.get('overrides', {}))
    cfg.update(spec.get('solver', {}))
    for k, v in changes.items():
        if k in schema.sampling:
            cfg[k] = v
        elif k.startswith('geometry.'):
            key = k.split('.', 1)[1]
            from .freeform import variable

            if geo and variable(geo, key, [v]):
                if key.startswith('pole.'):
                    i, j = map(int, key.split('.')[1:])
                    geo['control'][i][j] = v
                else:
                    geo[key] = v
                continue
            if not geo or key not in (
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
            if key in ('x_mm', 'y_mm', 'z_mm'):
                geo['center_mm']['xyz'.index(key[0])] = v
            else:
                geo[key] = v
        else:
            user[k] = v
    apply(cfg, roles, user)
    parts = check(cfg)
    out = checked(directory)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('工程生成目录须为空')
    meta = None
    if geo:
        schema.validate(dict(schema_version='2.0', extends='base.json', geometry=geo), 'recipe')
        if geo['part'] not in roles:
            raise ValueError('geometry.part 未绑定角色')
        idx = roles[geo['part']]
        cache_key = hashlib.sha256(
            encode(
                [
                    geo,
                    digest(geo['step']),
                    digest(cfg['cache']),
                    cfg['detector'],
                    cfg['width'],
                    cfg['pixels'],
                    cfg['axis'],
                    cfg.get('roi_face'),
                    cfg['materials'][idx].get('surfaces'),
                ]
            ).encode()
        ).hexdigest()
        if cfg.get('incident_face') or cfg.get('watch_faces'):
            mesh_store = None
        cached = mesh_store.get(cache_key) if mesh_store is not None else None
        if cached:
            path, face, skins, meta = cached
            if face:
                cfg['roi_face'] = deepcopy(face)
            if skins:
                cfg['materials'][idx]['surfaces'] = deepcopy(skins)
            shutil.copyfile(path / 'cover.step', out / 'cover.step')
            shutil.copyfile(path / 'model.npz', out / 'model.npz')
        else:
            parts, meta = edit(cfg, parts, idx, geo, out / 'cover.step')
            save_cache(out / 'model.npz', parts)
            if mesh_store is not None:
                mesh_store[cache_key] = (
                    out,
                    deepcopy(cfg.get('roi_face')),
                    deepcopy(cfg['materials'][idx].get('surfaces')),
                    meta,
                )
    else:
        shutil.copyfile(cfg['cache'], out / 'model.npz')
    cfg['cache'] = str(out / 'model.npz')
    doc = deepcopy(cfg)
    for j, (node, key) in enumerate(refs(doc)):
        if key == 'cache':
            node[key] = 'model.npz'
        else:
            p = Path(node[key])
            ext = p.suffix.lower()
            if ext not in ('.csv', '.ies', '.txt', '.dat') and not (key == 'path' and ext == '.lts'):
                raise ValueError('不支持的配光或参考文件格式')
            node[key] = f'input-{j}{ext}'
            shutil.copyfile(p, out / node[key])
    write(out / 'project.json', doc)
    cfg = open_flat(out / 'project.json')
    check(cfg)
    info = dict(
        schema_version='2.0',
        roles=roles,
        overrides=user,
        geometry=meta,
        mesh_sha256=digest(out / 'model.npz'),
        project_sha256=digest(out / 'project.json'),
    )
    if geo:
        info['design'] = dict(geo, step=Path(geo['step']).name)
        info['source_step_sha256'] = digest(geo['step'])
        info['step_sha256'] = digest(out / 'cover.step')
    write(out / 'build.json', info)
    return cfg, info


def summary(cfg, roles, detail=None):
    from .geometry import faces
    from assembly import get_parts
    from adaptive_trace import settings

    parts = get_parts(cfg)
    if detail is not None and not 0 <= detail < len(parts):
        raise ValueError('实体序号越界')
    items = []
    for i, p in enumerate(parts):
        d = dict(
            index=i, name=p['name'], volume_mm3=p['volume'], bbox_mm=p['bbox'], triangles=len(p['mesh'])
        )
        if detail == i:
            d['faces'] = faces(p)
        items.append(d)
    channels = sum(
        sum(c > 0 for c in l['mcd']) for l in [cfg, *cfg.get('extra_sources', [])] if l.get('enabled', True)
    )
    opts = settings(cfg)
    worst = (
        opts['max_batches'] * opts['batch_rays'] if cfg.get('auto_mode') == 'adaptive' else cfg['rays']
    ) * channels
    return dict(
        parts=items,
        roles=roles,
        parameters=catalog(cfg, roles),
        roi_face=cfg.get('roi_face'),
        mode=cfg.get('auto_mode', 'fixed'),
        max_total_rays=worst,
    )
