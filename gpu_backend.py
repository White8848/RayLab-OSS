"""CUDA Driver API, with an optional OptiX 9 traversal pipeline. Windows x64."""
import atexit
import ctypes as C
from contextlib import contextmanager
import math
from pathlib import Path
import threading

import numpy as np

from portable_trace import check_cancelled

ROOT = Path(__file__).resolve().parent / 'native'
P, A, I, U, B, F = C.c_void_p, C.c_char_p, C.c_int, C.c_uint, C.c_uint64, C.c_double
ref = C.byref
_lock = threading.RLock()
_device = None


@contextmanager
def _trace_lock(cancelled):
    # Another window may be tracing. Allow a queued job to stop independently.
    while not _lock.acquire(timeout=0.05):
        check_cancelled(cancelled)
    try:
        check_cancelled(cancelled)
        yield
    finally:
        _lock.release()


class Params(C.Structure):
    # Must exactly match native/trace.cu, including the 64-bit pointers.
    _fields_ = ([(key, B) for key in 'gas vertices grid totals paths'.split()] +
                [(key, F) for key in 'radius sin2 height width reflectivity ior absorption'.split()] +
                [(key, U) for key in 'pixels depth seed glass triangles begin count saved'.split()])


assert C.sizeof(Params) == 128


class Device:
    def __init__(self, optix_name='optix.ptx', ordinal=0):
        self.optix_name = optix_name
        self.driver = C.WinDLL('nvcuda.dll', winmode=0x800)  # System32
        self.optix = P()
        self.module = P()
        self.ctx = P()
        self.cu('Init', U(0))
        self.id = I()
        self.cu('DeviceGet', ref(self.id), I(ordinal))
        self.ordinal=ordinal
        name = C.create_string_buffer(256)
        self.cu('DeviceGetName', name, I(len(name)), self.id)
        self.name = name.value.decode(errors='replace')
        self.cu('DevicePrimaryCtxRetain', ref(self.ctx), self.id)

    def cu(self, call, *args):
        status = getattr(self.driver, 'cu'+call)(*args)
        if status:
            msg = A()
            self.driver.cuGetErrorString(status, ref(msg))
            detail = (msg.value or b'').decode(errors='replace')
            raise RuntimeError(f'CUDA {call} ({status}) {detail}')

    @contextmanager
    def active(self):
        self.cu('CtxPushCurrent_v2', self.ctx)
        try:
            yield
        finally:
            self.cu('CtxPopCurrent_v2', ref(P()))

    def close(self):
        with _lock, self.active():
            if self.optix:
                self.bridge.rl_close(self.optix)
                self.optix = P()
            if self.module:
                self.cu('ModuleUnload', self.module)
                self.module = P()
        self.cu('DevicePrimaryCtxRelease_v2', self.id)

    def prepare(self, backend):
        if backend == 'cuda' and not self.module:
            code = (ROOT/('assembly_cuda.ptx' if self.optix_name=='assembly.ptx' else 'cuda.ptx')).read_bytes()
            mod, fn = P(), P()
            self.cu('ModuleLoadData', ref(mod), A(code))
            try:
                # Reject stale modules before passing the assembly queue arguments.
                entry = b'led_queue_v4' if self.optix_name == 'assembly.ptx' else b'led'
                self.cu('ModuleGetFunction', ref(fn), mod, A(entry))
            except Exception:
                self.cu('ModuleUnload', mod)
                raise
            self.module, self.kernel = mod, fn
        elif backend == 'optix' and not self.optix:
            lib = C.CDLL(str(ROOT/'rayoptix.dll'))
            lib.rl_create.argtypes = [P, A, P, P, P]
            lib.rl_gas.argtypes = [P, B, U, B, B, P, P]
            lib.rl_launch.argtypes = [P, B, B, B, U]
            lib.rl_close.argtypes = [P]
            lib.rl_close.restype = None
            self.headers = np.zeros(96, dtype=np.uint8)
            err = C.create_string_buffer(8192)
            code = (ROOT/self.optix_name).read_bytes()
            if self.optix_name == 'assembly.ptx' and (
                    b'params[560]' not in code or b'__raygen__led_v4' not in code):
                raise RuntimeError('OptiX 追迹内核与表面接收器版本不匹配')
            rc = lib.rl_create(self.ctx, code, ref(self.optix),
                               self.headers.ctypes.data, err)
            if rc:
                raise RuntimeError(f'OptiX {rc} ' + err.value.decode(errors='replace'))
            self.bridge = lib

    def trace(self, cfg, mesh, backend, *, cancelled=None):
        check_cancelled(cancelled)
        ptrs = []

        def alloc(n):
            ptr = B()
            self.cu('MemAlloc_v2', ref(ptr), B(max(16, n)))
            ptrs.append(ptr)
            return ptr.value

        def upload(arr):
            dest = alloc(arr.nbytes)
            if arr.nbytes:
                self.cu('MemcpyHtoD_v2', B(dest), P(arr.ctypes.data), B(arr.nbytes))
            return dest

        def gas(vertices):
            sizes, handle = (B*2)(), B()
            for buf in [(0, 0), None]:
                scratch, output = buf or (alloc(sizes[0]), alloc(sizes[1]))
                rc = self.bridge.rl_gas(self.optix, vertices, len(mesh), scratch, output, sizes, ref(handle))
                if rc:
                    raise RuntimeError(f'OptiX GAS 构建失败 ({rc})')
            return handle.value

        optix = backend == 'optix'
        rays, n, depth = cfg['rays'], cfg['pixels'], cfg['max_bounces']
        if not optix and rays*len(mesh) > 20_000_000_000:
            raise ValueError('逐面 CUDA 求交量过大，请改用 OptiX，或减少面数和光线数')
        grid = np.zeros((n, n), np.float64)
        totals = np.zeros((4096, 4), np.float64)
        paths = np.full((min(128, rays), depth+2, 3), np.nan, np.float32)
        self.prepare(backend)
        try:
            vertices = upload(np.ascontiguousarray(mesh, np.float32))
            p = Params(gas(vertices) if optix and len(mesh) else 0,
                       vertices, upload(grid), upload(totals), upload(paths),
                       cfg['source_radius'], math.sin(math.radians(cfg['angle']))**2,
                       cfg['height'], cfg['width'], cfg['reflectivity'], cfg['ior'], cfg['absorption'],
                       n, depth, cfg['seed'], int(cfg['mode']=='glass'), len(mesh), 0, 0, len(paths))
            size = C.sizeof(p)
            dp = B(alloc(size))
            args = (P*1)(C.addressof(dp))
            if optix:
                sbt = upload(self.headers)
            # Keep individual dispatches bounded for desktop GPUs servicing a display.
            batch = 1 << (16 if cancelled is not None else 20)
            if not optix and len(mesh):
                batch = min(batch, max(256, 100_000_000//len(mesh)))
            for begin in range(0, rays, batch):
                check_cancelled(cancelled)
                p.begin, p.count = begin, min(batch, rays-begin)
                self.cu('MemcpyHtoD_v2', dp, ref(p), B(size))
                if optix:
                    rc = self.bridge.rl_launch(self.optix, sbt, dp, size, p.count)
                    if rc:
                        raise RuntimeError(f'OptiX 发射失败 ({rc})')
                else:
                    self.cu('LaunchKernel', self.kernel, U((p.count+127)//128), U(1), U(1),
                            U(128), U(1), U(1), U(0), P(), args, P())
                self.cu('CtxSynchronize')
            check_cancelled(cancelled)
            for arr, ptr in ((grid, p.grid), (totals, p.totals), (paths, p.paths)):
                self.cu('MemcpyDtoH_v2', P(arr.ctypes.data), B(ptr), B(arr.nbytes))
        finally:
            for ptr in reversed(ptrs):
                self.driver.cuMemFree_v2(ptr)
        label = 'OptiX 9 + CUDA' if optix else 'CUDA'
        return grid, paths, totals.sum(axis=0), f'{label} · {self.name}'


def run(cfg, mesh, backend, *, cancelled=None):
    global _device
    with _trace_lock(cancelled):
        ordinal = cfg.get('gpu_device', 0)
        if _device is None or _device.ordinal!=ordinal:
            if _device is not None:
                atexit.unregister(_device.close)
                _device.close()
                _device=None
            _device = Device(ordinal=ordinal)
            atexit.register(_device.close)
        with _device.active():
            return _device.trace(cfg, mesh, backend, cancelled=cancelled)
