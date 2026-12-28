"""Shared assembly transport driver for Metal, OptiX, CUDA BVH and multithreaded CPU."""

import atexit
import ctypes as C
import math
import numpy as np
from gpu_backend import Device, P, B, F, U, ref, _lock, _trace_lock

from light_sources import prepare_sources
import compute_device
import portable_trace
from portable_trace import check_cancelled, trace_callbacks
from camera_model import camera
from surface_tools import pack_surfaces
from transport_config import incident_faces, pack_transport

V = F * 3


class SceneParams(C.Structure):
    _fields_ = (
        [(k, B) for k in 'gas vertices part_ids mats grid totals losses paths'.split()]
        + [(k, V) for k in 'source detector axis horizontal vertical'.split()]
        + [(k, F) for k in 'half_x half_y twist width cone_cos exponent'.split()]
        + [('reserved', F * 4)]
        + [(k, U) for k in 'pixels depth seed triangles begin saved channel parts'.split()]
        + [(k, B) for k in 'skin_ids skins curves angular rays'.split()]
        + [(k, V) for k in 'emit_axis emit_h emit_v'.split()]
        + [(k, F) for k in 'distance aperture pupil_u pupil_v cutoff'.split()]
        + [(k, U) for k in 'angle_count ray_count'.split()]
        + [('tags', B), ('contacts', B), ('aux', V), ('aux_width', F), ('start_medium', C.c_int)]
        + [(k, U) for k in 'contact_count watch_count stride incident_count'.split()]
    )


assert C.sizeof(SceneParams) == 528
_gpu = None


def basis(axis):
    index = 'XYZ'.index(axis[1])
    vectors = np.eye(3)
    return (vectors[index] * (1 if axis[0] == '+' else -1), *np.delete(vectors, index, axis=0))


def material_buffer(materials, channel):
    coeff = np.zeros((len(materials), 9), np.float64)
    for i, spec in enumerate(materials):
        m = dict(spec, **spec.get('spectral', {}).get('RGB'[channel], {}))
        coeff[i] = [
            m['kind'] == 'glass',
            m['rho'],
            m['specular'],
            m['ior'],
            m['mu_a'],
            m['mu_s'] * m.get('loading', 3.0) / 3.0,
            m['g'],
            spec.get('parent', -1),
            spec.get('interface') == 'ideal',
        ]
    return coeff


def diffuse_cosines(curve):
    # Integrate polar intensity against solid angle, not against polar angle.
    theta, values = np.array(curve, float).T
    t = np.radians(theta)
    grid = np.unique(np.r_[np.linspace(t[0], t[-1], 16385), t, (t[:-1] + t[1:]) * 0.5])
    y = np.interp(grid, t, values / values.max()) * np.sin(grid)
    cdf = np.r_[0.0, np.cumsum(np.diff(grid) * (y[1:] + y[:-1]) * 0.5)]
    if not cdf[-1] > 0:
        raise ValueError('反射方向分布积分为零')
    return np.cos(np.interp(np.linspace(0, 1, 8193), cdf / cdf[-1], grid))


def surface_buffer(parts, materials, selected):
    if not any(m.get('roughness') or m.get('surfaces') or len(m.get('curve', [])) for m in materials):
        return None
    lookup, skins, curves = [], [], []

    def add(rule):
        curve = rule.get('curve', [])
        offset = -1
        if len(curve):
            offset = len(curves) * 8193
            curves.append(diffuse_cosines(curve))
        skins.append(
            [
                rule.get('mode') == 'coat',
                rule.get('rho', 0.0),
                rule.get('specular', 0.0),
                math.radians(rule.get('roughness', 0.0)),
                offset,
            ]
        )

    for i, _ in selected:
        local, rules = pack_surfaces(parts[i], materials[i])
        lookup.append((local + len(skins) + 1).astype(np.uint32))
        add(materials[i])
        for rule in rules:
            add(rule)
    if not lookup:
        return None
    return np.concatenate(lookup), np.array(skins, np.float64), np.array(curves, np.float64)


def _device(ordinal):
    global _gpu
    if _gpu is not None and _gpu.ordinal != ordinal:
        old, _gpu = _gpu, None
        atexit.unregister(old.close)
        old.close()
    if _gpu is None:
        _gpu = Device('assembly.ptx', ordinal=ordinal)
        atexit.register(_gpu.close)
    return _gpu


def run(cfg, parts, dies, prepared=None, details=None, *, cancelled=None, progress=None):
    check_cancelled(cancelled)
    sources = prepared if prepared is not None else prepare_sources(cfg, dies)
    settings = compute_device.options(cfg)
    callbacks = trace_callbacks(cancelled, progress)
    with _trace_lock(cancelled):
        attempts, notes = compute_device.plan(settings)
        for backend, ordinal in attempts:
            check_cancelled(cancelled)
            try:
                if backend == 'cpu':
                    threads = portable_trace.workers(
                        cfg['rays'], cfg['pixels'], len(parts), settings['threads'],
                        len(incident_faces(cfg)), len(cfg.get('watch_faces', [])),
                    )
                    outcome = _execute(None, cfg, parts, sources, backend, threads, **callbacks)
                elif backend == 'metal':
                    import metal_backend
                    name, reason = metal_backend.probe()
                    if not name:
                        raise RuntimeError(reason)
                    threads = 0
                    outcome = _execute(name, cfg, parts, sources, backend, 0, **callbacks)
                else:
                    threads = 0
                    gpu = _device(ordinal)
                    with gpu.active():
                        outcome = _execute(gpu, cfg, parts, sources, backend, 0, **callbacks)
            except (RuntimeError, OSError, AttributeError) as exc:
                check_cancelled(cancelled)
                if backend == 'cpu':
                    raise RuntimeError(' / '.join([*notes, 'CPU ' + str(exc)])) from exc
                notes.append(f'{backend.upper()} #{ordinal} 运行失败，{str(exc)[:500]}')
                continue
            check_cancelled(cancelled)
            if details is not None:
                details.update(outcome[-1])
                details.update(
                    compute_backend=backend,
                    gpu_device=ordinal,
                    cpu_threads=threads,
                    backend_note=' / '.join(notes),
                    requested_backend=settings['backend'],
                )
            return outcome[:-1]
    raise RuntimeError(' / '.join(notes) or '所选计算后端不可用')


_QUEUE_STRIDE = 72  # native/assembly.cu LiveRay
_STEPS = 8
_OPTIX_STEPS = 8


class OptixPass(C.Structure):
    _fields_ = [
        ('scene', SceneParams), ('incoming', B), ('outgoing', B),
        ('active', B), ('first', U), ('steps', U),
    ]


assert C.sizeof(OptixPass) == 560


def _optix_capacity(cc):
    return 524288 if cc >= 86 else 131072


def _cuda_capacity(cc):
    # Max queue pair per launch: 72, 36 or 9 MiB. A pass is limited to
    # eight events on large batches to bound work on display adapters.
    return 524288 if cc >= 100 else (262144 if cc >= 86 else 65536)


def _launch_optix(gpu, dp, params, sbt, count):
    size = C.sizeof(params)
    gpu.cu('MemcpyHtoD_v2', B(dp), ref(params), B(size))
    rc = gpu.bridge.rl_launch(gpu.optix, sbt, dp, size, count)
    if rc:
        raise RuntimeError(f'OptiX 光学内核运行失败 {rc}')


def _queued_trace(gpu, dp, count, depth, buffers, optix_pass=None, sbt=0, *, cancelled=None):
    """Compact long paths between bounded passes without reseeding or reducing depth."""
    a, b, counter = buffers
    active = count
    first = 0
    while active:
        check_cancelled(cancelled)
        chunk = _OPTIX_STEPS if optix_pass is not None else _STEPS
        steps = min(depth + 1 - first, chunk if active >= 4096 else 64)
        gpu.cu('MemsetD32_v2', B(counter), U(0), B(1))
        if optix_pass is not None:
            optix_pass.incoming = a if first else 0
            optix_pass.outgoing = b
            optix_pass.active = counter
            optix_pass.first, optix_pass.steps = first, steps
            _launch_optix(gpu, dp, optix_pass, sbt, active)
        else:
            values = [B(dp), U(active), B(a if first else 0), B(b), B(counter), U(first), U(steps)]
            args = (P * len(values))(*(C.addressof(v) for v in values))
            gpu.cu(
                'LaunchKernel', gpu.kernel, U((active + 127) // 128), U(1), U(1),
                U(128), U(1), U(1), U(0), P(), args, P(),
            )
        remaining = U()
        # The blocking count read also synchronizes this launch in the default stream.
        gpu.cu('MemcpyDtoH_v2', ref(remaining), B(counter), B(C.sizeof(remaining)))
        first += steps
        if remaining.value > active or (first > depth and remaining.value):
            raise RuntimeError('GPU 路径队列计数异常')
        a, b = b, a
        active = remaining.value


def _execute(gpu, cfg, parts, sources, backend, threads, *, cancelled=None, progress=None):
    check_cancelled(cancelled)
    cpu = backend == 'cpu'
    metal = backend == 'metal'
    cuda = not (cpu or metal)
    optix = backend == 'optix'
    if cuda:
        gpu.prepare(backend)
    ptrs = []

    def alloc(n):
        ptr = B()
        gpu.cu('MemAlloc_v2', ref(ptr), B(max(16, n)))
        ptrs.append(ptr)
        return ptr.value

    def upload(arr):
        assert arr.flags.c_contiguous
        if metal:
            # Metal binds buffers separately. Store one-based handles, never
            # host addresses, and keep zero for absent optional tables.
            ptrs.append(arr)
            return len(ptrs)
        if cpu:
            ptrs.append(arr)
            return arr.ctypes.data
        addr = alloc(arr.nbytes)
        if arr.nbytes:
            gpu.cu('MemcpyHtoD_v2', B(addr), P(arr.ctypes.data), B(arr.nbytes))
        return addr

    def build(addr, count):
        if count == 0:
            return 0
        sizes, handle = (B * 2)(), B()
        for scratch, output in ((0, 0), (None, None)):
            if scratch is None:
                scratch, output = alloc(sizes[0]), alloc(sizes[1])
            rc = gpu.bridge.rl_gas(gpu.optix, addr, count, scratch, output, sizes, ref(handle))
            if rc:
                raise RuntimeError(f'OptiX 三角网格加速结构错误 {rc}')
        return handle.value

    selected = [(i, part['mesh']) for i, part in enumerate(parts) if cfg['materials'][i]['kind'] != 'ignore']
    meshes = [np.asarray(x, np.float32) for i, x in selected]
    tri = np.ascontiguousarray(np.concatenate(meshes)) if meshes else np.empty((0, 3, 3), np.float32)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.isfinite(tri).all():
        raise ValueError('装配包含无效三角形')
    labels = (
        np.repeat(np.array([i for i, x in selected], np.uint32), [len(x) for i, x in selected])
        if selected
        else np.empty(0, np.uint32)
    )
    axis, h, v = basis(cfg['axis'])
    n, limit, rays = cfg['pixels'], cfg['max_bounces'], cfg['rays']
    pupil = camera(cfg)
    flux = np.bincount([src['channel'] for src in sources], [src['flux'] for src in sources], minlength=3)
    source_budget = np.zeros((len(sources), 7), float)
    tags, contacts, surfaces = pack_transport(cfg, parts, selected)
    watch = cfg.get('watch_faces', [])
    aux = cfg.get('aux_screen') or {}
    incident_count = len(incident_faces(cfg))
    stride = portable_trace.tally_stride(len(parts), len(watch), incident_count)
    tally = np.zeros(stride, float)
    hist = np.zeros((3, 2, n, n), np.float64)
    # Only screen illumination and luminance need per-channel images. Merge
    # incident grids directly in lumens as each source completes.
    incident_grids = np.zeros((incident_count, n, n), np.float64)
    image = np.zeros((2 + incident_count, n, n), np.float64)
    report = np.zeros((3, 11), np.float64)
    absorbed = np.zeros((3, len(parts)), np.float64)
    paths, colors = [], []
    try:
        check_cancelled(cancelled)
        sbt = upload(gpu.headers) if optix else 0
        vertices, ids = upload(tri), upload(labels)
        gas = build(vertices, len(tri)) if optix else upload(portable_trace.hierarchy(tri, cpu=cpu))
        check_cancelled(cancelled)
        dp = alloc(C.sizeof(OptixPass if optix else SceneParams)) if cuda else 0
        faces = surface_buffer(parts, cfg['materials'], selected)
        sp = tuple(upload(x) for x in faces) if faces is not None else (0, 0, 0)
        mp = [upload(material_buffer(cfg['materials'], ch)) for ch in range(3)]
        if cuda:
            cc = next((d['cc'] for d in compute_device.inventory()[0] if d['index'] == gpu.ordinal), 0)
            if optix:
                batch = min(rays, _optix_capacity(cc))
            else:
                batch = min(rays, _cuda_capacity(cc))
            queues = None
            if optix:
                # Keep the original single-pass path for tiny jobs or tight VRAM.
                size = _QUEUE_STRIDE * batch
                if batch >= 4096 and limit + 1 > _OPTIX_STEPS:
                    free, total = B(), B()
                    gpu.cu('MemGetInfo_v2', ref(free), ref(total))
                    if 2 * size + 4 <= free.value // 2:
                        base = alloc(2 * size + 4)
                        queues = base, base + size, base + 2 * size
                if queues is None and cancelled is not None:
                    # Without the path queue a launch runs all bounces at once.
                    batch = min(batch, 4096)
            else:
                queues = alloc(_QUEUE_STRIDE * batch), alloc(_QUEUE_STRIDE * batch), alloc(4)
        tag_ptr = upload(tags) if tags.size else 0
        link_ptr = upload(contacts) if contacts.size else 0
        start = len(ptrs)
        for j, src in enumerate(sources):
            check_cancelled(cancelled)
            channel = src['channel']
            scale = src['flux'] / flux[channel]
            loss = np.zeros((128, stride), float)
            sums = np.zeros((4096, 11), float)
            # A fixed global preview budget keeps large arrays practical.
            saved = min(rays, max(1, min(64, 384 // len(sources)))) if j < 384 else 0
            polylines = np.full((saved, limit + 2, 3), np.nan, np.float32)
            if j:
                image.fill(0.)
            angles = src['angular']
            ray_data = src['rays']
            seed = (cfg['seed'] + src['index'] * 0x85EBCA6B) & 0xFFFFFFFF
            p = SceneParams(
                gas,
                vertices,
                ids,
                mp[channel],
                upload(image),
                upload(sums),
                upload(loss),
                upload(polylines),
                V(*src['origin']),
                V(*cfg['detector']),
                V(*axis),
                V(*h),
                V(*v),
                src['half_x'],
                src['half_y'],
                src['twist'],
                cfg['width'],
                math.cos(math.radians(cfg['angle'])),
                src['exponent'],
                (F * 4)(),
                n,
                limit,
                seed,
                len(tri),
                0,
                saved,
                channel,
                len(parts),
                *sp,
                upload(angles) if angles.size else 0,
                upload(ray_data) if ray_data.size else 0,
                V(*src['axis']),
                V(*src['horizontal']),
                V(*src['vertical']),
                pupil['distance'] if pupil['enabled'] else 0.0,
                pupil['diameter'] / 2,
                pupil['u'],
                pupil['v'],
                cfg.get('cutoff', 1.0e-8),
                len(angles),
                len(ray_data),
                tag_ptr, link_ptr, V(*aux.get('center',[0.,0.,0.])), aux.get('width',0.),
                src.get('medium',-1), len(cfg.get('contacts',[])), len(watch), stride, incident_count,
            )

            def report_progress(done, index=j):
                progress(index * rays + done, len(sources) * rays)

            callbacks = trace_callbacks(cancelled, report_progress if progress is not None else None)
            if cpu:
                portable_trace.trace(p, rays, threads, image, sums, loss, **callbacks)
            elif metal:
                import metal_backend
                metal_backend.trace(p, rays, ptrs, **callbacks)
            else:
                for begin in range(0, rays, batch):
                    check_cancelled(cancelled)
                    p.begin = begin
                    count = min(batch, rays - begin)
                    if optix:
                        params = OptixPass(p)
                        if queues is None or count < 4096:
                            params.steps = limit + 1
                            _launch_optix(gpu, dp, params, sbt, count)
                            gpu.cu('CtxSynchronize')
                        else:
                            _queued_trace(gpu, dp, count, limit, queues, params, sbt, cancelled=cancelled)
                    else:
                        gpu.cu('MemcpyHtoD_v2', B(dp), ref(p), B(C.sizeof(p)))
                        _queued_trace(gpu, dp, count, limit, queues, cancelled=cancelled)
                    if progress is not None:
                        report_progress(begin + count)
                check_cancelled(cancelled)
                for dest, addr in ((image, p.grid), (sums, p.totals), (loss, p.losses), (polylines, p.paths)):
                    if dest.nbytes:
                        gpu.cu('MemcpyDtoH_v2', P(dest.ctypes.data), B(addr), B(dest.nbytes))
            check_cancelled(cancelled)
            paths.append(polylines)
            colors.extend([channel] * len(polylines))
            stats = sums.sum(axis=0)
            source_budget[j] = [src['index'], channel, src['flux'], *(stats[:4] * src['flux'] / rays)]
            image[:2] *= scale
            hist[channel] += image[:2]
            if incident_count:
                image[2:] *= src['flux'] / rays
                incident_grids += image[2:]
            report[channel] += stats * scale
            all_flux = loss.sum(axis=0)
            absorbed[channel] += all_flux[:len(parts)] * scale
            tally += all_flux * (src['flux']/rays)
            # One GAS for all lamps, bounded temporary memory per launch.
            if not cuda:
                del ptrs[start:]
            else:
                while len(ptrs) > start:
                    gpu.cu('MemFree_v2', ptrs.pop())
    finally:
        if cuda:
            for ptr in reversed(ptrs):
                gpu.driver.cuMemFree_v2(ptr)
    if cpu:
        mode = 'CPU 高精度' if compute_device.MACOS else 'CPU'
        label = f'{mode} · {threads} 线程 · ' + compute_device.cpu_name()
    elif metal:
        label = f'Metal GPU 实验版 · {gpu}'
    else:
        label = ('OptiX 9 + CUDA' if optix else 'CUDA BVH') + ' · ' + gpu.name
    _, incident, reflected, transmitted, surf_abs = tally[:5*len(parts)].reshape(5,-1)
    recv = tally[5*len(parts):]
    extra = dict(part_incident=incident, part_reflected=reflected, part_transmitted=transmitted,
                 part_surface_absorbed=surf_abs, receiver_flux={}, receiver_absorbed={})
    for k, face in enumerate(watch):
        extra['receiver_flux'][face['name']] = float(recv[2*k])
        extra['receiver_absorbed'][face['name']] = float(recv[2*k+1])
    if aux:
        extra['receiver_flux'][aux['name']] = float(recv[-1])
    if incident_count:
        for grid, surface in zip(incident_grids, surfaces):
            if surface is None:
                grid /= (cfg['width']*.001/n)**2
            else:
                from surface_receiver import cell_areas
                grid.ravel()[:] /= cell_areas(surface) * 1.e-6
        incident_fluxes = recv[2*len(watch):-1].copy()
        extra.update(incident_grids=incident_grids, incident_fluxes=incident_fluxes, incident_surfaces=surfaces,
                     incident_grid=incident_grids[0], incident_flux=float(incident_fluxes[0]))
    return hist, report, absorbed, np.concatenate(paths), np.asarray(colors), label, flux, source_budget, extra
