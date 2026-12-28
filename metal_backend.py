"""Apple Silicon assembly transport. No Metal initialization in CPU mode."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import platform
import re
import sys
from time import perf_counter

import numpy as np

_NATIVE = Path(__file__).resolve().parent / 'native'
_LIBRARY = bytes(_NATIVE / ('raylab.metallib' if (_NATIVE / 'raylab.metallib').is_file()
                            else 'raylab.metal'))
_INPUTS = 'gas vertices part_ids mats skin_ids skins curves angular rays tags contacts'.split()
_DUMMY = np.zeros(16, np.uint32)
_CHECKPOINT = C.CFUNCTYPE(C.c_int, C.c_uint32)


def supported_chip(brand):
    match = re.match(r'^Apple M([1-9]\d*)\b', brand.strip(), flags=re.IGNORECASE)
    return bool(match and int(match[1]) >= 4)


@lru_cache(maxsize=1)
def _bridge():
    lib = C.CDLL(str(_NATIVE / 'librl_metal.dylib'))
    lib.rl_metal_probe.argtypes = [C.c_char_p, C.c_char_p, C.c_uint32]
    lib.rl_metal_probe.restype = C.c_int
    inputs = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_uint64), C.c_uint32, C.c_uint32]
    message = [C.c_char_p, C.c_uint32]
    lib.rl_metal_trace_v3.argtypes = inputs + message
    lib.rl_metal_trace_v3.restype = C.c_int
    if hasattr(lib, 'rl_metal_trace_v4'):
        lib.rl_metal_trace_v4.argtypes = inputs + [_CHECKPOINT] + message
        lib.rl_metal_trace_v4.restype = C.c_int
    return lib


def _device_name():
    msg = C.create_string_buffer(1024)
    code = _bridge().rl_metal_probe(_LIBRARY, msg, len(msg))
    name = msg.value.decode('utf8', errors='replace')
    if code or not name:
        raise RuntimeError(name or 'Metal 初始化失败')
    return name


@lru_cache(maxsize=1)
def probe():
    """Only offer the device after a real device dispatch and a known-answer check."""
    import compute_device

    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        return None, 'Metal 加速仅支持 Apple M4 及更新芯片的 Mac。'
    brand = compute_device.cpu_name()
    if not supported_chip(brand):
        return None, f'当前芯片为 {brand}，Metal 加速需要 Apple M4 或更新芯片。'
    try:
        name = _device_name()
        _check_device(name)
    except (OSError, AttributeError, RuntimeError, ArithmeticError, MemoryError, ValueError) as exc:
        return None, f'Metal 自检未通过，建议使用 CPU 高精度。{exc}'
    return name, ''


def _header(p):
    # Header in metal_trace.metal. Keep the random seed and counts as integers.
    h = np.empty(54, np.uint32)
    h.view(np.float32)[:39] = [
        *p.source, *p.detector, *p.axis, *p.horizontal, *p.vertical,
        *p.emit_axis, *p.emit_h, *p.emit_v, *p.aux,
        p.half_x, p.half_y, p.twist, p.width, p.cone_cos, p.exponent, p.distance,
        p.aperture, p.pupil_u, p.pupil_v, p.cutoff, p.aux_width,
    ]
    h[39:] = [p.pixels, p.depth, p.seed, p.triangles, p.saved, p.channel, p.parts,
              p.angle_count, p.ray_count, p.start_medium & 0xffffffff, p.contact_count,
              p.watch_count, p.stride, p.incident_count, int(bool(p.skins)) | (2 if p.tags else 0)]
    if not np.isfinite(h.view(np.float32)[:39]).all():
        raise RuntimeError('参数超出 Metal 单精度范围，请使用 CPU 高精度。')
    return h


def _dispatch(arrays, rays, *, cancelled=None, progress=None):
    n = len(arrays)
    pointers = (C.c_void_p * n)(*(a.ctypes.data for a in arrays))
    sizes = (C.c_uint64 * n)(*(a.nbytes for a in arrays))
    msg = C.create_string_buffer(1024)
    lib = _bridge()
    if cancelled is None and progress is None:
        code = lib.rl_metal_trace_v3(_LIBRARY, pointers, sizes, n, rays, msg, len(msg))
    else:
        from portable_trace import TraceCancelled

        if not hasattr(lib, 'rl_metal_trace_v4'):
            # This is an incompatible installation, not a failed GPU dispatch.
            raise ValueError('当前 Metal 计算库不支持中途停止，请更新 RayLab 或重新编译 Metal 计算库。')
        failure = None

        @_CHECKPOINT
        def checkpoint(done):
            nonlocal failure
            try:
                if done and progress is not None:
                    progress(done)
                return int(cancelled is not None and bool(cancelled()))
            except BaseException as exc:
                # ctypes cannot propagate Python exceptions through a C callback.
                failure = exc
                return 1

        code = lib.rl_metal_trace_v4(_LIBRARY, pointers, sizes, n, rays, checkpoint, msg, len(msg))
        if failure is not None:
            raise failure
        if code == 2:
            raise TraceCancelled()
    if code:
        raise RuntimeError(msg.value.decode('utf8', errors='replace') or 'Metal 追迹失败')


def trace(p, rays, handles, *, cancelled=None, progress=None):
    """Bind complete buffers. Never reinterpret a host address on the GPU."""
    buffers = [_header(p)]
    for field in _INPUTS:
        index = getattr(p, field)
        data = handles[index - 1] if index else _DUMMY
        if data.dtype == np.float64:
            if field == 'skins' and np.any(data[:, 4] >= 2**24):
                raise RuntimeError('表面曲线索引超出单精度范围，请使用 CPU 高精度。')
            data = data.astype(np.float32)
            if not np.isfinite(data).all():
                raise RuntimeError('光学数据超出单精度范围，请使用 CPU 高精度。')
        buffers.append(data if data.size else _DUMMY)
    outputs = [handles[i - 1] for i in (p.grid, p.totals, p.losses, p.paths)]
    # Output storage is zeroed float64, the same width as a two-word counter.
    # The optional path buffer can be empty past the preview budget.
    try:
        arrays = buffers + [a if a.size else _DUMMY.copy() for a in outputs]
        if cancelled is None and progress is None:
            _dispatch(arrays, rays)
        else:
            _dispatch(arrays, rays, cancelled=cancelled, progress=progress)
    except MemoryError as exc:
        raise RuntimeError('Metal 缓冲区内存不足') from exc
    for dest in outputs[:3]:
        np.multiply(dest.view(np.uint64), 2.0**-24, out=dest)
    stats = outputs[1].sum(axis=0)
    if (stats[:4].sum() != rays or outputs[0][0].sum() != stats[0]
            or outputs[0][1].sum() != stats[4] or outputs[2][:, :p.parts].sum() != stats[2]):
        raise RuntimeError('Metal 光通量核对失败，请改用 CPU 高精度。')


def _trial(name, backend, count, *, beam, workers=1):
    """Synthetic two-triangle mirror. Exercises the production BVH, dispatch and readback."""
    from assembly import default_project, material
    from assembly_gpu import _execute
    from gpu_backend import _lock

    cfg = default_project()
    cfg.update(materials=[dict(material('mirror', rho=.75), specular=1.)],
               axis='+Z', detector=[0., 0., 1.], width=8., angle=60.,
               pixels=31, max_bounces=8, rays=count)
    points = np.array([[-4., -4., -1.], [4., -4., -1.], [4., 4., -1.], [-4., 4., -1.]])
    parts = [dict(mesh=points[[[0, 1, 2], [0, 2, 3]]])]
    fixed = np.array([[.125, 0., 0., 0., 0., -1., 1.]])
    src = dict(channel=0, flux=1., index=0, origin=(0., 0., 0.), axis=(0., 0., -1.),
               horizontal=(1., 0., 0.), vertical=(0., 1., 0.), half_x=0., half_y=0.,
               twist=0., exponent=2., angular=np.empty(0), rays=fixed if beam else np.empty(0))
    with _lock:
        start = perf_counter()
        result = _execute(name, cfg, parts, [src], backend, workers)
        elapsed = perf_counter() - start
    return result, elapsed


def _check_device(name):
    count = 8193
    result, _ = _trial(name, 'metal', count, beam=True)
    image, stats, absorbed, paths = result[:4]
    if not (stats[0, 0] == image[0, 0, 15, 15] == count * .75
            and stats[0, 2] == absorbed[0, 0] == count * .25
            and np.allclose(paths[:, :3, 2], [0., -1., 1.], atol=1.e-5)):
        raise RuntimeError('反射、吸收或光路与已知值不符。')


def benchmark():
    """Run locally on the target Mac, with no user model or network access."""
    import compute_device
    import portable_trace

    name, reason = probe()
    if not name:
        raise RuntimeError(reason)
    count = 1_000_003
    workers = portable_trace.workers(count, 31, 1, compute_device.threads_available())
    _trial(None, 'cpu', 8193, beam=False, workers=workers)
    cpu, a = _trial(None, 'cpu', count, beam=False, workers=workers)
    gpu, b = _trial(name, 'metal', count, beam=False)
    delta = float(np.max(np.abs(cpu[1][0, :5] - gpu[1][0, :5])) / count)
    if delta > .001:
        raise RuntimeError(f'两种模式的通量差异超过发射量的 0.1% ({delta:.4%})')
    return dict(device=name, scene='synthetic mirror', rays=count, cpu_threads=workers,
                cpu_seconds=a, metal_seconds=b, speedup=a/b, max_flux_delta_over_emitted=delta)
