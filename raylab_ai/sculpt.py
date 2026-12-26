"""Multi-scale control-net search. The fixed topology predicts promising changes
only. Every shortlisted change is independently rebuilt and traced by study.py.
"""

from copy import deepcopy
import numpy as np
from . import freeform
from .project import apply, compile_project, write, read, digest, open_flat


def expand(task, spec):
    geo = spec.get('geometry', {})
    if geo.get('shape') != 'freeform' or geo.get('rows', 1) * geo.get('columns', 1) != 1:
        raise ValueError('sculpt 需要一个非阵列自由曲面')
    if task.get('objective', 'maximize_uniformity') != 'maximize_uniformity':
        raise ValueError('sculpt 目标应为 maximize_uniformity')
    if any(k.startswith('geometry.') for k in task['variables']):
        raise ValueError('sculpt 自动调整全部内点，修改尺寸或单点请使用常规 optimize')
    _, d = freeform.data(geo)
    h = abs(geo['height_mm'])
    radius = task.get('sculpt_span_mm', 0.8)
    for i in range(1, len(d) - 1):
        for j in range(1, d.shape[1] - 1):
            low = max(min(d[i, j], 0.005), d[i, j] - radius) / h
            high = min(1.0, (d[i, j] + radius) / h)
            task['variables'][f'geometry.pole.{i}.{j}'] = [low, high]


class Preview:
    """Deform only the spline vertices in the STEP mesh. Keep all shared edges fixed."""

    def __init__(self, cfg, spec, meta, roles):
        import assembly, assembly_gpu

        self.roles = roles
        self.cfg = cfg
        self.parts = assembly.get_parts(cfg)
        geo = spec['geometry']
        self.index = roles[geo['part']]
        p = self.parts[self.index]
        self.part = dict(p, mesh=p['mesh'].copy())
        self.parts = list(self.parts)
        self.parts[self.index] = self.part
        self.area = p['face_ids'] == meta['geometry']['freeform_faces'][0]
        t = p['mesh'][self.area]
        coords, self.which = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
        self.which = self.which.reshape(-1, 3)
        self.points = coords.copy()
        n, h, v = assembly_gpu.basis(cfg['axis'])
        u, v = freeform.axes(h, v, geo.get('rotation_deg', 0))
        self.r, d = freeform.data(geo)
        self.height = geo['height_mm']
        self.d = d / abs(self.height)
        self.center = np.array(geo['center_mm'])
        self.normal = n
        x, y = ((coords - self.center) @ np.column_stack((u, v)) / (2 * self.r) + 0.5).T
        self.inner = (x > 1e-6) & (x < 1 - 1e-6) & (y > 1e-6) & (y < 1 - 1e-6)
        self.bu = freeform.basis(len(d), x)
        self.bv = freeform.basis(d.shape[1], y)
        self.plane = coords + np.outer((self.center - coords) @ n, n)
        # Catch angular and CAD indexing errors before running the batch.
        if np.max(abs(self.vertices(self.d) - coords)) > 2.0e-4:
            raise ValueError('预览网格偏离 STEP 初始面')

    def vertices(self, d):
        z = np.sum((self.bu @ d) * self.bv, axis=1) * self.height
        return self.plane - np.outer(z, self.normal)

    def evaluate(self, params, settings):
        import assembly

        cfg = deepcopy(self.cfg)
        cfg.update(settings)
        d = self.d.copy()
        user = {}
        for k, v in params.items():
            if k.startswith('geometry.pole.'):
                i, j = map(int, k.split('.')[2:])
                d[i, j] = v
            else:
                user[k] = v
        apply(cfg, self.roles, user)
        self.points[self.inner] = self.vertices(d)[self.inner]
        self.part['mesh'][self.area] = self.points[self.which]
        res = assembly.simulate(cfg, self.parts)
        m = res['metrics']
        return dict(
            u=m['uniformity'],
            cv=m['cv'],
            brightness=m['mean'],
            backend=res['compute_backend'],
            truncated=res['truncated'] / res['emitted'],
            boundary=res['boundary_flux'] / res['emitted'],
        )


def perturb(net, source, limits, step, rng):
    """Correlated bumps, grooves and off-axis redistributions at several scales."""
    x, y = source
    changed = net.copy()
    for _ in range(rng.integers(1, 5)):
        u, v = rng.uniform(-0.85, 0.85, 2)
        rx, ry = np.exp(rng.uniform(-2.0, -0.12, 2))
        alpha = rng.uniform(-np.pi, np.pi)
        a, b = np.cos(alpha), np.sin(alpha)
        kernel = np.exp(
            -((((x - u) * a + (y - v) * b) / rx) ** 2) - ((-(x - u) * b + (y - v) * a) / ry) ** 2
        )
        if rng.random() < 0.4:
            kernel = (kernel + kernel[:, ::-1]) * 0.5
        changed += step * rng.normal() * kernel
    return np.clip(changed, *limits)


def generate(task, spec, preview, index, records):
    """Propose a diverse CAD shortlist. Preview scores never enter the final ranking."""
    bounds = task['variables']
    pop = task.get('population', 8)
    factor = task.get('preview_factor', 6)
    count = pop * factor
    rng = np.random.default_rng(task.get('search_seed', 42) + index)
    mat = [k for k in bounds if not k.startswith('geometry.')]
    lo, hi = np.array([bounds[k] for k in mat]).T
    net = preview.d
    lower, upper = net.copy(), net.copy()
    ix = {
        (i, j): f'geometry.pole.{i}.{j}' for i in range(1, len(net) - 1) for j in range(1, net.shape[1] - 1)
    }
    for pair, key in ix.items():
        lower[pair], upper[pair] = bounds[key]
    grid = np.meshgrid(*(2 * freeform.greville(k) - 1 for k in net.shape), indexing='ij')
    step = task.get('sculpt_span_mm', 0.8) / abs(preview.height)
    min_b = task.get('constraints', {}).get('min_brightness_cd_m2', 0)

    def rank(q):
        m = q['metrics']
        return (
            m['u']
            - 0.22 * m['cv']
            - 0.95 * max(0, 1 - m['brightness'] / max(1.0, min_b * 1.014))
            - float(m['boundary'] > 0.0001 or m['truncated'] > 0.001)
        )

    parents = [
        e['params']
        for e in sorted((v for v in records if v.get('feasible')), key=lambda v: -v['score'])[:4]
    ]
    settings = dict(
        seed=task['seed'],
        rays=task.get('preview_rays', min(350000, task['screen_rays'])),
        auto_mode='fixed',
    )
    if 'backend' in task:
        settings.update(backend=task['backend'], strict_backend=task['backend'] != 'auto')
    rows = []
    for k in range(count):
        if k and k % max(4, pop) == 0:
            parents = [e['params'] for e in sorted(rows, key=rank, reverse=True)[: max(3, pop)]]
        d = net.copy()
        scale = rng.uniform(0.28, 1.1) / (index + 1) ** 0.32
        if parents and k % 7 != 6:
            parent = parents[int(rng.integers(len(parents)))]
            for pair, key in ix.items():
                d[pair] = parent[key]
            z = np.array([parent[key] for key in mat]) + scale * rng.normal(size=len(mat)) * 0.18 * (
                hi - lo
            )
        else:
            z = rng.uniform(lo, hi)
        d = perturb(d, grid, (lower, upper), step * scale, rng)
        params = dict(zip(mat, map(float, np.clip(z, lo, hi))))
        params.update({key: float(d[pair]) for pair, key in ix.items()})
        rows.append(dict(params=params, metrics=preview.evaluate(params, settings)))
    if len({q['metrics']['backend'] for q in rows}) > 1:
        raise ValueError('预览批次后端发生变化')
    leaders = sorted(rows, key=rank, reverse=True)[:pop]
    return dict(approximate=True, settings=settings, proposals=[q['params'] for q in leaders], samples=rows)


def shortlist(out, state, task, base, spec, roles, index, records, cache):
    from tempfile import TemporaryDirectory

    key = f'preview-{index+1:03d}.json'
    path = out / key
    record = state.setdefault('preview', {})
    if key in record:
        if digest(path) != record[key]:
            raise ValueError('曲面初筛记录有改动')
        return read(path)['proposals']
    if 'preview' not in cache:
        with TemporaryDirectory(dir=out) as folder:
            cfg, meta = compile_project(base, spec, roles, {}, folder)
            cache['preview'] = Preview(cfg, spec, meta, roles)
    result = generate(task, spec, cache['preview'], index, records)
    write(path, result)
    record[key] = digest(path)
    write(out / 'state.json', state)
    return result['proposals']
