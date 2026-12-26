"""Machine-local device policy. CPU tracing and module import never probe GPUs."""

import ctypes as C
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from app_paths import WORK_DIR

SETTINGS = WORK_DIR / "compute-device.json"
MODES = ('auto', 'optix', 'cuda', 'metal', 'cpu')
MACOS = sys.platform == 'darwin'


def threads_available():
    return min(256, max(1, os.cpu_count() or 1))


def validate_options(data):
    if not isinstance(data, dict):
        raise ValueError('计算设置格式错误')
    backend = data.get('backend', 'cpu' if MACOS else 'auto')
    device = data.get('device', -1)
    threads = data.get('threads', 0)
    if backend not in MODES:
        raise ValueError('未知计算后端')
    if type(device) != int or device < -1:
        raise ValueError('无效的 GPU 设备编号')
    if type(threads) != int or not 0 <= threads <= 256:
        raise ValueError('CPU 线程数应在 0 至 256 之间')
    return dict(backend=backend, device=device, threads=min(threads, threads_available()))


def local_settings():
    try:
        result = validate_options(json.loads(SETTINGS.read_text('utf-8-sig')))
    except (OSError, ValueError):
        result = validate_options({})
    if MACOS:
        # This Mac has one eligible GPU. Auto and prefer-Metal are equivalent.
        mode = 'metal' if result['backend'] in ('auto', 'metal') else 'cpu'
        result.update(backend=mode, device=-1)
    elif result['backend'] == 'metal':
        result.update(backend='auto', device=-1)
    return result


def save_settings(data):
    values = validate_options(data)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=SETTINGS.parent, delete=False) as stream:
        json.dump(values, stream)
    os.replace(stream.name, SETTINGS)


def options(cfg):
    local = local_settings()
    if 'RAYLAB_BACKEND' in os.environ:
        local['backend'] = os.environ['RAYLAB_BACKEND'].lower()
    if 'RAYLAB_CPU_THREADS' in os.environ:
        local['threads'] = int(os.environ['RAYLAB_CPU_THREADS'])
    # Programmatic requests are strict by default for reproducible benchmarks.
    # The interactive app treats a GPU selection as a preference.
    for option, key in [('backend', 'backend'), ('device', 'gpu_device'), ('threads', 'cpu_threads')]:
        if key in cfg:
            local[option] = cfg[key]
    result = validate_options(local)
    result['strict'] = bool(cfg.get('strict_backend', 'backend' in cfg and cfg['backend'] != 'auto'))
    result['threads'] = result['threads'] or threads_available()
    return result


@lru_cache(maxsize=2)
def _mac_hardware(key):
    try:
        return subprocess.check_output(
            ['/usr/sbin/sysctl', '-n', key], text=True, stderr=subprocess.DEVNULL, timeout=2
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def cpu_name():
    if MACOS:
        return _mac_hardware('machdep.cpu.brand_string') or f'{platform.machine()} CPU'
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'
        ) as key:
            return ' '.join(winreg.QueryValueEx(key, 'ProcessorNameString')[0].split())
    except (OSError, ImportError):
        return 'x64 CPU'


@lru_cache(maxsize=1)
def inventory():
    if MACOS:
        try:
            from metal_backend import probe

            name, reason = probe()
        except (ImportError, OSError, RuntimeError) as exc:
            return [], str(exc)
        if not name:
            return [], reason or '未检测到可用的 Metal 设备'
        return [dict(index=0, name=name, backend='metal')], ''
    cards = []
    errors = []
    try:
        lib = C.WinDLL('nvcuda.dll', winmode=0x800)

        def call(name, *args):
            rc = getattr(lib, 'cu' + name)(*args)
            if rc:
                msg = C.c_char_p()
                lib.cuGetErrorString(rc, C.byref(msg))
                raise RuntimeError(f'CUDA {name} ({rc}) ' + (msg.value or b'').decode(errors='replace'))

        call('Init', 0)
        count = C.c_int()
        call('DeviceGetCount', C.byref(count))
        for i in range(count.value):
            try:
                dev = C.c_int()
                name = C.create_string_buffer(256)
                memory = C.c_size_t()
                major, minor = C.c_int(), C.c_int()
                call('DeviceGet', C.byref(dev), i)
                call('DeviceGetName', name, len(name), dev)
                call('DeviceTotalMem_v2', C.byref(memory), dev)
                call('DeviceGetAttribute', C.byref(major), 75, dev)
                call('DeviceGetAttribute', C.byref(minor), 76, dev)
                cards.append(
                    dict(
                        index=i,
                        name=name.value.decode(errors='replace'),
                        memory=memory.value,
                        cc=10 * major.value + minor.value,
                    )
                )
            except (OSError, RuntimeError, AttributeError) as exc:
                errors.append(str(exc))
    except (OSError, AttributeError, RuntimeError) as exc:
        errors.append(str(exc))
    return cards, ' / '.join(errors)


def refresh_inventory():
    if MACOS:
        try:
            from metal_backend import probe
            probe.cache_clear()
        except (ImportError, OSError):
            pass  # inventory reports a missing backend in the dialog.
    inventory.cache_clear()
    return inventory()


def plan(settings):
    """Select one device at a time, never split work across graphics cards."""
    mode = settings['backend']
    if mode == 'cpu':
        return [('cpu', None)], []
    if MACOS or mode == 'metal':
        fallback = [('cpu', None)] if mode == 'auto' or not settings.get('strict') else []
        if not MACOS:
            return fallback, ['Metal 加速需要配备 M4 或更新芯片的 Mac。']
        if mode in ('auto', 'metal'):
            if settings.get('device', -1) not in (-1, 0):
                return fallback, ['此 Mac 仅支持默认的 Metal 设备。']
            cards, problem = inventory()
            if not cards:
                return fallback, [problem]
            return [('metal', 0)] + fallback, []
        name = 'OptiX' if mode == 'optix' else 'CUDA'
        return fallback, [f'macOS 版不支持 {name}，可使用 CPU 或 Metal。']
    cards, problem = inventory()
    requested = settings['device']
    if requested >= 0:
        cards = [c for c in cards if c['index'] == requested]
    ordered = sorted(cards, key=lambda x: (-x['cc'], -x['memory'], x['index']))
    notes = [problem] if problem else []
    if not ordered and not notes:
        notes.append('未找到可用的 NVIDIA 显卡' if requested < 0 else f'未找到指定显卡 #{requested}')
    elif ordered and not any(c['cc'] >= 60 for c in ordered):
        notes.append('可见设备的计算能力低于 6.0')
    modes = {'auto': ['optix', 'cuda'], 'optix': ['optix'], 'cuda': ['cuda']}[mode]
    if settings['strict'] and mode != 'auto':
        modes = [mode]
    queue = []
    for backend in modes:
        minimum = 75 if backend == 'optix' else 60
        queue.extend((backend, c['index']) for c in ordered if c['cc'] >= minimum)
    if mode == 'optix' and not any(c['cc'] >= 75 for c in ordered) and ordered:
        notes.append('当前 OptiX 内核的计算能力要求为 7.5 或更高')
    if not settings['strict'] or mode == 'auto':
        queue.append(('cpu', None))
    return queue, notes


def driver_version():
    """Read the display driver version where NVIDIA ships its system utility."""
    if MACOS:
        return ''

    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
    if not exe.is_file():
        return ""
    try:
        proc = subprocess.run(
            [str(exe), "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            timeout=1.5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        values = proc.stdout.decode(errors="ignore").strip().splitlines()
        if proc.returncode == 0 and values and values[0].replace('.', '').isdigit():
            return values[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def physical_cores():
    if MACOS:
        count = _mac_hardware('hw.physicalcpu')
        return int(count) if count.isdecimal() else None
    # psutil is optional, the Windows core count is informational only.
    try:
        import psutil

        return psutil.cpu_count(logical=False)
    except (ImportError, OSError, NotImplementedError):
        return None
