"""RayLab 光度计算入口。所有长度用毫米，输入和输出光通量用 lm，照度用 lx。"""
import time
import numpy as np

from scene import validate, build_mesh
from portable_trace import TraceCancelled, check_cancelled


def simulate(cfg=None, *, cancelled=None):
    start = time.perf_counter()
    check_cancelled(cancelled)
    cfg = validate(cfg)
    mesh = build_mesh(cfg)
    check_cancelled(cancelled)
    selected = cfg['backend']
    import compute_device
    if compute_device.MACOS and selected == 'auto':
        # This basic scene uses a different solver from the Metal assembly tracer.
        selected = 'cpu'
    settings=compute_device.options({} if selected=='auto' else {'backend':selected})
    options,notes=compute_device.plan(settings)
    for name,ordinal in options:
        check_cancelled(cancelled)
        try:
            if name == 'cpu':
                from cpu_reference import run
                import numba
                old=numba.get_num_threads()
                try:
                    numba.set_num_threads(min(settings['threads'],numba.config.NUMBA_NUM_THREADS))
                    counts, paths, totals = run(cfg, mesh, cancelled=cancelled)
                finally:
                    numba.set_num_threads(old)
                backend = 'CPU · Numba'
            else:
                from gpu_backend import run
                counts, paths, totals, backend = run(dict(cfg,gpu_device=ordinal), mesh, name,
                                                      cancelled=cancelled)
            break
        except TraceCancelled:
            raise
        except Exception as exc:
            check_cancelled(cancelled)
            if selected != 'auto':
                raise
            notes.append(f'{name.upper()} 未运行成功（{exc}）')
    else:
        raise RuntimeError('；'.join(notes))
    check_cancelled(cancelled)
    # Check the detector independently of the global bookkeeping.
    if not (np.isfinite(totals).all() and np.isfinite(counts).all()
            and counts.min() >= 0 and totals.min() >= -1e-8
            and np.isclose(totals.sum(), cfg['rays'], rtol=1e-8, atol=1e-7)
            and np.isclose(counts.sum(), totals[0], rtol=1e-8, atol=1e-7)):
        raise ArithmeticError('光通量核对失败，请检查几何尺寸和参数。')
    lm = cfg['flux']/cfg['rays']
    area_m2 = (cfg['width']*1e-3/cfg['pixels'])**2
    captured, escaped, absorbed, truncated = (float(x*lm) for x in totals)
    if truncated > cfg['flux']*0.001:
        notes.append(f'有 {truncated/cfg["flux"]:.2%} 光通量未完成追迹，请检查几何或增加反弹上限。')
    return dict(grid=counts*(lm/area_m2), mesh=mesh, paths=paths, captured=captured,
                escaped=escaped, absorbed=absorbed, truncated=truncated, backend=backend,
                warning='；'.join(notes), seconds=time.perf_counter()-start)
