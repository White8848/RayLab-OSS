"""Portable scene acceleration and deterministic parallel CPU reduction on Windows and macOS."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys
from threading import Lock

import numpy as np

_cache = None
_MAX_WIDE_BYTES = 512 << 20
_CHUNK_RAYS = 2048


class TraceCancelled(Exception):
    """A user stop is not a backend failure and must never trigger a retry."""


def check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise TraceCancelled()


def trace_callbacks(cancelled, progress):
    """Keep the original calling convention for non-interactive traces."""
    if cancelled is None and progress is None:
        return {}
    return dict(cancelled=cancelled, progress=progress)


@lru_cache(maxsize=1)
def library():
    from assembly_gpu import SceneParams

    filename = 'librl_cpu_v3.dylib' if sys.platform == 'darwin' else 'rl_cpu_v3.dll'
    dll = C.CDLL(str(Path(__file__).resolve().parent / 'native' / filename))
    dll.rl_bvh.argtypes = [C.c_void_p, C.c_uint, C.c_void_p]
    dll.rl_bvh.restype = C.c_uint64
    dll.rl_pack_cpu.argtypes = [C.c_void_p, C.c_uint64, C.c_uint, C.c_void_p]
    dll.rl_pack_cpu.restype = C.c_uint64
    dll.rl_param_size.argtypes = []
    dll.rl_param_size.restype = C.c_uint
    if dll.rl_param_size() != C.sizeof(SceneParams) or not hasattr(dll, 'rl_trace_wide_v4'):
        raise RuntimeError(f'CPU 内核版本不匹配，请检查 {filename}')
    dll.rl_trace_wide_v4.argtypes = [C.POINTER(SceneParams), C.c_uint]
    dll.rl_trace_wide_v4.restype = C.c_int
    return dll


def hierarchy(tri, *, cpu=False):
    """Called with the shared tracing lock. Compare contents, never rely on pointer reuse."""
    global _cache
    if not len(tri):
        return np.empty(0, np.uint8)
    if _cache is not None and np.array_equal(tri, _cache[0]):
        return _layout(cpu)
    if (
        tri.dtype != np.float32
        or not tri.flags.c_contiguous
        or tri.shape[1:] != (3, 3)
        or len(tri) > 0x3FFFFFFF
    ):
        raise ValueError('BVH 三角网格输入格式或尺寸错误')
    data = np.empty(68 * len(tri), np.uint8)
    size = library().rl_bvh(tri.ctypes.data, len(tri), data.ctypes.data)
    if not 0 < size <= data.nbytes:
        raise MemoryError('无法构建光线求交加速结构')
    _cache = [tri.copy(), data[:size].copy(), None]
    del data
    return _layout(cpu)


@lru_cache(maxsize=1)
def _can_vectorize():
    if sys.platform == 'darwin':
        return False
    try:
        # PF_AVX2_INSTRUCTIONS_AVAILABLE includes OS support for vector registers.
        return bool(C.windll.kernel32.IsProcessorFeaturePresent(40))
    except (OSError, AttributeError):
        return False


def _layout(cpu):
    raw = _cache[1]
    if not cpu or not _can_vectorize():
        return raw
    if _cache[2] is None:
        n = len(_cache[0])
        size = library().rl_pack_cpu(raw.ctypes.data, raw.nbytes, n, _cache[0].ctypes.data)
        # Avoid committing a second large scene if the base BVH is all that fits.
        if not size or size > _MAX_WIDE_BYTES:
            _cache[2] = raw
            return raw
        try:
            storage = np.empty(size + 63, np.uint8)
        except MemoryError:
            return raw
        offset = (-storage.ctypes.data) % 64
        packed = storage[offset : offset + size]
        packed[:raw.size] = raw
        if library().rl_pack_cpu(packed.ctypes.data, packed.nbytes, n, _cache[0].ctypes.data) != size:
            raise RuntimeError('CPU 包围盒布局转换失败')
        _cache[2] = packed
    return _cache[2]


def tally_stride(parts, watches, incident_count):
    # Native audit row: five part tallies, two per watch, one per incident
    # grid and one reserved for the auxiliary screen.
    return 5*parts + 2*watches + incident_count + 1


def workers(rays, pixels, parts, threads, incident_count=0, watches=0):
    # Give each native worker private accumulators. Limit the extra storage for
    # very high-resolution sensors; never change sensor sampling or ray count.
    stride = tally_stride(parts, watches, incident_count)
    amount = 8 * ((2 + incident_count) * pixels * pixels + 4096 * 11 + 128 * stride)
    return max(1, min(threads, (rays + 511) // 512, (512 << 20) // amount))


def trace(p, rays, count, image, sums, loss, *, cancelled=None, progress=None):
    check_cancelled(cancelled)
    kernel = library().rl_trace_wide_v4
    chunk = _CHUNK_RAYS if cancelled is not None or progress is not None else rays
    completed = 0
    progress_lock = Lock()

    def block(i):
        nonlocal completed
        check_cancelled(cancelled)
        q = type(p).from_buffer_copy(p)
        q.begin = rays * i // count
        end = rays * (i + 1) // count
        # C.CDLL releases the GIL. Each path is indexed by a unique global ray.
        a, b, c = (
            (image, sums, loss)
            if i == 0
            else (np.zeros_like(image), np.zeros_like(sums), np.zeros_like(loss))
        )
        q.grid, q.totals, q.losses = a.ctypes.data, b.ctypes.data, c.ctypes.data
        # Keep the same private tallies and global ray order across chunks.
        while q.begin < end:
            check_cancelled(cancelled)
            n = min(chunk, end - q.begin)
            if kernel(C.byref(q), n):
                raise RuntimeError('CPU 追迹失败')
            q.begin += n
            if progress is not None:
                with progress_lock:
                    check_cancelled(cancelled)
                    completed += n
                    progress(completed)
        check_cancelled(cancelled)
        return a, b, c

    if count == 1:
        block(0)
        return
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix='RayLab') as pool:
        chunks = pool.map(block, range(count))
        next(chunks)
        for a, b, c in chunks:
            check_cancelled(cancelled)
            image += a
            sums += b
            loss += c
