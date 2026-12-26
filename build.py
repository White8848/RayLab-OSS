"""Rebuild native kernels and the OptiX bridge with local development tools."""
import argparse
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
from portable_build import VENDOR, zig_executable

ROOT = Path(__file__).resolve().parent


def ptx(only_assembly=False):
    libdir = VENDOR/'nvidia/cuda_nvrtc/bin'
    P, S, I, A = C.c_void_p, C.c_size_t, C.c_int, C.c_char_p
    with os.add_dll_directory(str(libdir)):
        builtins = C.WinDLL(str(libdir/'nvrtc-builtins64_128.dll'))
        rtc = C.WinDLL(str(libdir/'nvrtc64_120_0.dll'))
        def fn(name, *args):
            f = getattr(rtc, 'nvrtc'+name)
            f.argtypes = args
            f.restype = I
            return f
        create = fn('CreateProgram', P, A, A, I, P, P)
        compile_program = fn('CompileProgram', P, I, P)
        destroy = fn('DestroyProgram', P)
        def check(code):
            if code:
                raise RuntimeError(f'NVRTC failed ({code})')
        def read(prog, name):
            n = S()
            check(fn('Get'+name+'Size', P, P)(prog, C.byref(n)))
            buf = C.create_string_buffer(n.value)
            check(fn('Get'+name, P, P)(prog, buf))
            return buf.value
        # Supply headers from memory so that include paths also work in Chinese directories.
        hdir = VENDOR/'optix/include'
        headers = {f.relative_to(hdir).as_posix().encode(): f.read_bytes() for f in hdir.rglob('*.h')}
        arr = A*len(headers)
        names, bodies = arr(*headers.keys()), arr(*headers.values())
        for backend in (('assembly',) if only_assembly else ('cuda', 'optix', 'assembly')):
            opts = [b'--std=c++17', b'--gpu-architecture=compute_75']
            if backend != 'cuda':
                opts += [b'-DUSE_OPTIX=1', b'-default-device']
            prog = P()
            source = (ROOT/'native/trace.cu').read_bytes()
            if backend == 'assembly':
                common = source[source.index(b'#define D static'):source.index(b'// Non-sequential')]
                source = (ROOT/'native/assembly.cu').read_bytes().replace(b'// @trace_helpers',common)
            check(create(C.byref(prog), source, (backend+'.cu').encode(), len(headers), bodies, names))
            try:
                result = compile_program(prog, len(opts), (A*len(opts))(*opts))
                log = read(prog, 'ProgramLog')
                if log:
                    print(log.decode(errors='replace'))
                check(result)
                code = read(prog, 'PTX')
                (ROOT/'native'/f'{backend}.ptx').write_bytes(code)
                print(backend, len(code), 'bytes')
            finally:
                destroy(C.byref(prog))


def bridge():
    env = os.environ.copy()
    env['ZIG_GLOBAL_CACHE_DIR'] = str(ROOT/'work/zig-cache')
    env['ZIG_LOCAL_CACHE_DIR'] = str(ROOT/'work/zig-local')
    subprocess.run([zig_executable(), 'c++', '-target', 'x86_64-windows-gnu',
                    '-std=c++17', '-O2', '-shared', '-fno-exceptions', '-fno-rtti', '-nostdlib++',
                    '-I' + str(VENDOR/'optix/include'), '-I' + str(VENDOR/'nvidia/cuda_runtime/include'),
                    'native/optix_bridge.cpp', '-o', 'native/rayoptix.dll', '-lcfgmgr32', '-ladvapi32'],
                   check=True, cwd=ROOT, env=env)


def launcher():
    env = os.environ.copy()
    env['ZIG_GLOBAL_CACHE_DIR'] = str(ROOT/'work/zig-cache')
    env['ZIG_LOCAL_CACHE_DIR'] = str(ROOT/'work/zig-local')
    zig = zig_executable()
    subprocess.run([zig, 'rc', '/fo', '../work/launcher.res', 'launcher.rc'],
                   cwd=ROOT/'native', env=env, check=True)
    subprocess.run([zig, 'build-exe', '-target', 'x86_64-windows-gnu', '-O', 'ReleaseFast',
                    '-fstrip', '--subsystem', 'windows', 'native/launcher.c', 'work/launcher.res',
                    '-femit-bin=RayLab.exe', '-lc', '-luser32'],
                   cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    mac = sys.platform == 'darwin'
    cli.add_argument('component', choices=['cpu'] if mac else ['all', 'ptx', 'bridge', 'launcher', 'assembly', 'portable', 'cpu'], nargs='?', default='cpu' if mac else 'all')
    part = cli.parse_args().component
    (ROOT / 'work').mkdir(exist_ok=True)
    if part in ('all', 'ptx'):
        ptx()
    if part == 'assembly':
        ptx(True)
    if part in ('all','portable','assembly','cpu'):
        import portable_build
        portable_build.cpu()
        if part != 'cpu':
            portable_build.cuda()
    if part in ('all', 'bridge'):
        bridge()
    if part in ('all', 'launcher'):
        launcher()
