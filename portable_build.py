"""Compile the existing assembly ray loop for portable CUDA and native CPU traversal."""

import ctypes as C
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'native'
TMP = ROOT / 'work' / 'portable_build'
VENDOR = Path(os.environ.get('RAYLAB_VENDOR', ROOT / 'vendor')).resolve()


def zig_executable():
    configured = os.environ.get('ZIG_EXE')
    if configured:
        return str(Path(configured).resolve(strict=True))
    local = ROOT / 'work/compiler/ziglang/zig.exe'
    if local.is_file():
        return str(local)
    binary = shutil.which('zig')
    if binary:
        return binary
    raise FileNotFoundError('找不到 Zig 编译器。请安装 Zig 0.13 并配置 PATH 或 ZIG_EXE。')


def shared(cpu):
    kernel = (SRC / 'assembly.cu').read_text('utf8')
    helpers = (SRC / 'trace.cu').read_text('utf8')
    helpers = helpers[
        helpers.index('D Vec v(') : helpers.index('#ifdef USE_OPTIX', helpers.index('D Vec v('))
    ]
    traversal = (SRC / 'portable_bvh.h').read_text('utf8')
    if cpu:
        traversal += (SRC / 'cpu_wide.h').read_text('utf8')
        mode = '#define RL_CPU 1\n'
    else:
        mode = '#define RL_QUEUE 1\n#define D static __forceinline__ __device__\n'
        traversal += (SRC / 'cuda_bvh.cuh').read_text('utf8')
    return mode + kernel.replace('#include <optix.h>', '').replace('// @trace_helpers', helpers + traversal)


def cpu():
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / 'ray_shared.inc').write_text(shared(True), encoding='utf8')
    if sys.platform == 'darwin':
        if os.uname().machine != 'arm64':
            raise SystemExit('请在 Apple 芯片 Mac 上使用原生 arm64 Python 构建。')
        subprocess.run([
            'xcrun', 'clang++', '-arch', 'arm64', '-std=c++17', '-O3',
            '-ffp-contract=off', '-fno-exceptions', '-fno-rtti', '-fvisibility=hidden',
            '-dynamiclib', '-Wl,-install_name,@rpath/librl_cpu_v3.dylib',
            '-Iwork/portable_build', 'native/portable_cpu.cpp', '-o', 'native/librl_cpu_v3.dylib',
        ], check=True, cwd=ROOT)
        return
    env = os.environ.copy()
    env['ZIG_GLOBAL_CACHE_DIR'] = str(ROOT / 'work/zig-cache')
    env['ZIG_LOCAL_CACHE_DIR'] = str(ROOT / 'work/zig-local')
    subprocess.run(
        [
            zig_executable(),
            'c++',
            '-target',
            'x86_64-windows-gnu',
            '-std=c++17',
            '-O3',
            '-ffp-contract=off',
            '-fno-exceptions',
            '-fno-rtti',
            '-nostdlib++',
            '-shared',
            '-s',
            '-Iwork/portable_build',
            'native/portable_cpu.cpp',
            '-o',
            'native/rl_cpu_v3.dll',
        ],
        env=env,
        cwd=ROOT,
        check=True,
    )


def cuda():
    source = shared(False)
    lib = VENDOR / 'nvidia/cuda_nvrtc/bin'
    with os.add_dll_directory(str(lib)):
        builtins = C.WinDLL(str(lib / 'nvrtc-builtins64_128.dll'))
        rtc = C.WinDLL(str(lib / 'nvrtc64_120_0.dll'))
        prog = C.c_void_p()
        if rtc.nvrtcCreateProgram(C.byref(prog), source.encode(), b'assembly_cuda.cu', 0, None, None):
            raise RuntimeError('NVRTC create failed')
        try:
            opts = (C.c_char_p * 2)(b'--std=c++17', b'--gpu-architecture=compute_60')
            rc = rtc.nvrtcCompileProgram(prog, 2, opts)
            n = C.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
            log = C.create_string_buffer(n.value)
            rtc.nvrtcGetProgramLog(prog, log)
            if log.value:
                print(log.value.decode(errors='replace'))
            if rc or rtc.nvrtcGetPTXSize(prog, C.byref(n)):
                raise RuntimeError('NVRTC compile failed')
            code = C.create_string_buffer(n.value)
            if rtc.nvrtcGetPTX(prog, code):
                raise RuntimeError('PTX read failed')
            (SRC / 'assembly_cuda.ptx').write_bytes(code.value)
        finally:
            rtc.nvrtcDestroyProgram(C.byref(prog))


if __name__ == '__main__':
    cpu()
    if sys.platform == 'win32':
        cuda()
