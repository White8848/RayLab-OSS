"""Build the Metal kernel and a test-only, sequential C++ build of the same code."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'native'
TEMP = ROOT / 'work/metal'


def generate():
    """Share the optical transport loop and binary BVH with the CPU/CUDA builds."""
    kernel = (SRC / 'assembly.cu').read_text('utf8').split('// @trace_helpers', 1)[1]
    bvh = (SRC / 'portable_bvh.h').read_text('utf8')
    src = bvh + '\n' + kernel
    # MSL requires an explicit address space on pointers and references. Only
    # the immutable BVH / optical tables and the output buffers live in device
    # memory. Per-ray state, including the Params view, is thread-local.
    src = src.replace('const Node&', 'device const Node&')
    src = re.sub(r'\b(const Params|Vec|double|bool|u32)&', r'thread \1&', src)
    src = re.sub(r'\bconst (Node|float3|u32|double)\s*\*', r'device const \1*', src)
    src = src.replace('float3* path=', 'device float3* path=')
    src = re.sub(r'\bdouble\* (stat|audit|receivers)=', r'device Counter* \1=', src)
    src = src.replace('float3', 'packed_float3').replace('double', 'float')
    src = src.replace('1.e40', '1.e32')
    src = src.replace('sincos(p.twist,&sn,&cs)', 'rl_sincos(p.twist,sn,cs)')
    src = src.replace('sample(', 'random_open(').replace('nearest(', 'nearest_binary(')
    # Explicit float suffixes also prevent silent promotions in the C++ build.
    src = re.sub(r'(?<![\w.])(\d+\.\d*|\.\d+)([eE][-+]?\d+)?(?![\w.])', r'\1\2f', src)
    TEMP.mkdir(parents=True, exist_ok=True)
    (TEMP / 'metal_shared.inc').write_text(src, encoding='utf8')


def build(runtime_metal=False):
    generate()
    shader = SRC / 'metal_trace.metal'
    if sys.platform == 'darwin':
        library = SRC / 'raylab.metallib'
        source = SRC / 'raylab.metal'
        if runtime_metal:
            shared = (TEMP / 'metal_shared.inc').read_text('utf8')
            source.write_text(shader.read_text('utf8').replace('#include "metal_shared.inc"', shared),
                              encoding='utf8')
        else:
            air = TEMP / 'raylab.air'
            subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-I', TEMP, '-c', shader, '-o', air], check=True)
            subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib', air, '-o', library], check=True)
        flags = ['xcrun', 'clang++', '-arch', 'arm64', '-std=c++17', '-O3', '-dynamiclib']
        subprocess.run([*flags, '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal',
                        '-Wl,-install_name,@rpath/librl_metal.dylib', SRC / 'metal_bridge.mm',
                        '-o', SRC / 'librl_metal.dylib'], check=True)
        # Don't let a prior build's shader shadow the selected one in source runs.
        (library if runtime_metal else source).unlink(missing_ok=True)
        target = TEMP / 'reference.dylib'
    else:
        flags = [os.environ.get('ZIG_EXE', 'zig'), 'c++', '-std=c++17', '-O2',
                 '-fno-exceptions', '-fno-rtti', '-nostdlib++', '-shared']
        target = TEMP / 'reference.dll'
    subprocess.run([*flags, '-ffp-contract=off', '-I', TEMP, '-x', 'c++', shader, '-o', target],
                   check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-metal', action='store_true',
                        help='Compile the shader on first use instead of using the offline Metal tools')
    build(**vars(parser.parse_args()))
