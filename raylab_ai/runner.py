"""Numerical runs never import the desktop or require a window."""

import csv
from pathlib import Path
import time
import numpy as np
from .project import write, encode, check, digest, read, checked, open_flat, refs
from adaptive_trace import solve, STATUS
from engineering_study import export_study


def artifact_hashes(out):
    return {p.name: digest(p) for p in Path(out).iterdir() if p.is_file() and p.name != 'result.json'}


def completed(out):
    out = checked(out)
    file = out / 'result.json'
    if not file.is_file():
        return None
    record = read(file)
    if not record.get('files') or record['files'] != artifact_hashes(out):
        raise ValueError('缓存结果或输入发生变化，请重新运行到新目录')
    return record


def table(path, rows):
    if not rows:
        return
    with checked(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def maps(out, cfg, r):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import colormaps

    n = cfg['pixels']
    width = cfg['width']
    i = 'XYZ'.index(cfg['axis'][1])
    u, v = [a for a in range(3) if a != i]
    x, y = ['XYZ'[k] for k in (u, v)]
    center = np.asarray(cfg['detector'])[[u, v]]
    xx, yy = center[:, None] + ((np.arange(n) + 0.5) / n - 0.5) * width
    mask = r['roi_mask']
    image = r['luminance']
    data = np.where(mask, image, np.nan)
    extra = {}
    if 'incident_grids' in r:
        extra['incident_grids'] = r['incident_grids']
        extra['incident_faces'] = np.array([(f['part'], f['id']) for f in r['incident_results']], dtype=np.int64)
        surfaces = r.get('incident_surfaces', [])
        if any(s is not None for s in surfaces):
            from surface_receiver import cell_areas, centers_mm
            extra['incident_surface_mask'] = np.array([s is not None for s in surfaces])
            for j, s in enumerate(surfaces):
                if s is None:
                    continue
                prefix = f'surface_{j}_'
                part = r['parts'][r['incident_results'][j]['part']]
                extra[prefix+'xyz_mm'] = centers_mm(s, part)
                extra[prefix+'area_mm2'] = cell_areas(s)
                for key in ('triangles', 'counts', 'cuts'):
                    extra[prefix+key] = s[key]
    np.savez_compressed(
        out / 'fields.npz',
        luminance=image,
        roi_mask=mask,
        rgb_luminance=r['rgb_luminance'],
        grid=r['grid'],
        x_mm=xx,
        y_mm=yy,
        **extra,
    )
    with (out / 'luminance.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow([f'{y}_mm / {x}_mm [cd/m²]', *xx])
        for py, row in zip(yy, data):
            w.writerow([py, *['' if np.isnan(t) else float(t) for t in row]])
    m = r['metrics']
    k = round(width / m['tile_mm'])
    ids = np.floor((np.arange(n) + 0.5) * k / n).astype(int)
    code = (ids[:, None] * k + ids[None, :])[mask]
    count = np.bincount(code)
    keep = count >= max(1, 0.55 * (n / k) ** 2)
    if not keep.any():
        keep = count > 0
    cells = np.flatnonzero(keep)
    values = np.bincount(code, weights=image[mask])[keep] / count[keep]
    assert np.allclose(np.percentile(values, [10, 90]), [m['p10'], m['p90']])
    markers = {}
    for name, j in [('brightest_tile', values.argmax()), ('darkest_tile', values.argmin())]:
        row, col = divmod(int(cells[j]), k)
        markers[name] = {
            x + '_mm': center[0] + ((col + 0.5) / k - 0.5) * width,
            y + '_mm': center[1] + ((row + 0.5) / k - 0.5) * width,
            'cd_m2': float(values[j]),
        }
    fig = Figure(figsize=(6.6, 5.6), dpi=145, layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    hm = ax.imshow(
        data,
        origin='lower',
        extent=[center[0] - width / 2, center[0] + width / 2, center[1] - width / 2, center[1] + width / 2],
        cmap=colormaps['inferno'],
        interpolation='nearest',
        vmin=0,
    )
    fig.colorbar(hm, ax=ax, label='cd/m²', shrink=0.85)
    ax.set(
        xlabel=x + ' (mm)',
        ylabel=y + ' (mm)',
        title=f"U {m['uniformity']:.2%}    |    {m['mean']:.1f} cd/m²    |    {r['total_rays']:,} rays",
    )
    fig.savefig(out / 'luminance.png')
    return dict(
        **markers,
        pixels=int(mask.sum()),
        tile_mm=m['tile_mm'],
        below_half_mean_fraction=float(np.mean(image[mask] < m['mean'] * 0.5)),
        dark_pixel_fraction=float(np.mean(image[mask] == 0)),
    )


def run(cfg, out, *, full=True, callback=None, cancelled=None):
    out = checked(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / name).exists()
        for name in (
            'simulation.log',
            'energy.json',
            'convergence.csv',
            'convergence.json',
            'luminance.csv',
            'luminance.png',
            'result.json',
            'fields.npz',
            'diagnostics.json',
        )
    ):
        raise FileExistsError('结果目录已存在')
    check(cfg)
    log = out / 'simulation.log'

    def emit(row):
        with log.open('a', encoding='utf8') as f:
            f.write(encode(row) + '\n')
        if callback:
            callback(row)

    emit(dict(event='start', seed=cfg['seed'], mode=cfg.get('auto_mode', 'fixed')))
    r = solve(cfg, on_row=lambda item: emit(dict(event='batch', **item)), cancelled=cancelled)
    if r is None:
        raise InterruptedError('已停止')
    m = r['metrics']
    h = r.get('convergence', {})
    status = h.get('status', 'fixed')
    info = dict(
        status=status,
        backend=r['compute_backend'],
        device=r['backend'],
        requested=r['requested_backend'],
        backend_note=r['backend_note'],
        seed=cfg['seed'],
        batches=h.get('batches', 1),
        rays=r['total_rays'],
        seconds=r['seconds'],
        uniformity_pct=100 * m['uniformity'],
        u_half95_pp=100 * m['u_half95'] if m.get('u_half95') is not None else None,
        mean_cd_m2=m['mean'],
        brightness_half95_pct=100 * m['mean_rel_half95'] if m.get('mean_rel_half95') is not None else None,
        efficiency=m['efficiency'],
        warnings=[r['warning']] if r['warning'] else [],
    )
    energy = {
        k: float(r[k])
        for k in (
            'emitted',
            'absorbed',
            'captured',
            'escaped',
            'truncated',
            'cone_flux',
            'reflected_flux',
            'scatter_flux',
            'direct_flux',
            'boundary_flux',
            'wall_flux',
        )
    }
    energy['closure_error_lm'] = abs(
        energy['emitted'] - sum(energy[k] for k in ('absorbed', 'escaped', 'captured', 'truncated'))
    )
    energy.update(
        part_absorbed_lm=dict(
            zip([str(i) + ' ' + p['name'] for i, p in enumerate(r['parts'])], r['part_absorbed'])
        ),
        channel_budget_lm=r['channel_budget'],
        source_budget_lm=r['source_budget'],
    )
    write(out / 'energy.json', energy)
    diag = dict(
        warnings=info['warnings'],
        geometry_warning=energy['boundary_flux'] / energy['emitted'] > 0.0001,
        truncated_fraction=energy['truncated'] / energy['emitted'],
    )
    if full:
        diag.update(maps(out, cfg, r))
    if h:
        export_study(h, out / 'convergence.csv')
        write(out / 'convergence.json', h)
    write(out / 'diagnostics.json', diag)
    emit(dict(event='finish', **info))
    out_doc = dict(
        schema_version='2.0',
        summary=info,
        metrics=m,
        diagnostics=diag,
        input_hashes={Path(node[k]).name: digest(node[k]) for node, k in refs(cfg)},
        settings={
            k: cfg[k]
            for k in cfg
            if k.startswith('auto_')
            or k in ('rays', 'seed', 'backend', 'strict_backend', 'cpu_threads', 'gpu_device')
        },
        files=artifact_hashes(out),
    )
    if 'incident_results' in r:
        out_doc['incident_results'] = r['incident_results']
    write(out / 'result.json', out_doc)
    return out_doc
