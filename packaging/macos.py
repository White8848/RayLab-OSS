"""Build and test the macOS disk image on an Apple Silicon Mac."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
VERSION = '0.1.0-beta.5'
PYTHON = '3.12.16'
BUILD = '20261215'
RUNTIME_SHA256 = '608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255'


def run(*command, cwd=ROOT, **kwargs):
    print('+', *command, flush=True)
    subprocess.run(command, cwd=cwd, check=True, **kwargs)


def sha256(file):
    h = hashlib.sha256()
    with file.open('rb') as src:
        for block in iter(lambda: src.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def embed_python(tmp, resources):
    archive = tmp / 'python.tar.gz'
    url = (f'https://github.com/astral-sh/python-build-standalone/releases/download/{BUILD}/'
           f'cpython-{PYTHON}%2B{BUILD}-aarch64-apple-darwin-install_only_stripped.tar.gz')
    run('curl', '-fsSL', '--retry', '3', '-o', archive, url)
    if sha256(archive) != RUNTIME_SHA256:
        raise ValueError('The CPython archive failed verification')
    run('tar', '-xzf', archive, '-C', resources)
    home = resources / 'python'
    python = home / 'bin/python3.12'
    run(python, '-I', '-B', '-m', 'pip', '--isolated', 'install', '--disable-pip-version-check',
        '--no-compile', '--no-cache-dir', '--require-hashes', '--only-binary=:all:',
        '-r', ROOT / 'packaging/macos.lock')
    if not (home / 'lib/libpython3.12.dylib').is_file():
        raise RuntimeError('Embedded CPython shared library is missing')
    return python


def bundle(tmp, app, arch, runtime_metal=False):
    contents = app / 'Contents'
    resources = contents / 'Resources'
    sources = resources / 'app'
    launcher = contents / 'MacOS/RayLab'
    launcher.parent.mkdir(parents=True)
    sources.mkdir(parents=True)
    run(sys.executable, '-B', 'packaging/build_metal.py', *(['--runtime-metal'] if runtime_metal else []))
    python = embed_python(tmp, resources)
    run(python, '-B', 'build.py', 'cpu')
    run('xcrun', 'clang', '-fobjc-arc', '-O2', '-arch', arch, '-framework', 'Foundation',
        'native/mac_launcher.m', '-o', launcher)
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    libraries = ['native/librl_cpu_v3.dylib', 'native/librl_metal.dylib',
                 'native/raylab.metal' if runtime_metal else 'native/raylab.metallib']
    for rel in files + libraries:
        p = Path(rel)
        if ((p.parent.as_posix() in ('.', 'raylab_ai') and p.suffix == '.py'
             and p.name not in ('portable_build.py', 'build.py'))
            or (p.parent.as_posix() == 'ai/schemas' and p.name.endswith('.schema.json'))
            or rel in ('LICENSE', 'THIRD_PARTY.md', 'native/raylab.ico') or rel in libraries):
            (sources / p).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / p, sources / p)
    icons = tmp / 'RayLab.iconset'
    icons.mkdir()
    for side in (16, 32, 128, 256, 512):
        for scale, suffix in ((1, ''), (2, '@2x')):
            n = str(side * scale)
            run('sips', '-s', 'format', 'png', '-z', n, n, ROOT / 'native/raylab.ico',
                '--out', icons / f'icon_{side}x{side}{suffix}.png')
    run('iconutil', '-c', 'icns', icons, '-o', resources / 'RayLab.icns')
    info = dict(CFBundleName='RayLab', CFBundleDisplayName='RayLab',
                CFBundleIdentifier='com.github.white8848.raylab', CFBundleExecutable='RayLab',
                CFBundlePackageType='APPL', CFBundleIconFile='RayLab.icns',
                CFBundleShortVersionString=VERSION.split('-')[0], CFBundleVersion=VERSION.rsplit('.', 1)[-1],
                CFBundleDevelopmentRegion='zh_CN', LSMinimumSystemVersion='14.0',
                NSHighResolutionCapable=True, NSPrincipalClass='NSApplication')
    (contents / 'Info.plist').write_bytes(plistlib.dumps(info))
    run('codesign', '--force', '--sign', '-', app)
    run('codesign', '--verify', '--strict', app)
    run(python, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v',
        env=dict(os.environ, RAYLAB_TEST_REQUIRE_REFERENCE='1', RAYLAB_TEST_ASSEMBLY_BACKEND='cpu'))


def verify_image(tmp, dmg):
    mount = tmp / '安装 验证'
    mount.mkdir()
    run('hdiutil', 'verify', dmg)
    run('hdiutil', 'attach', dmg, '-nobrowse', '-readonly', '-mountpoint', mount)
    try:
        app = mount / 'RayLab.app'
        run('codesign', '--verify', '--strict', app)
        run(app / 'Contents/MacOS/RayLab', '--self-test', cwd=tmp, timeout=100,
            env=dict(os.environ, QT_QPA_PLATFORM='cocoa'))
        if not (Path(os.environ['RAYLAB_USER_DIR']) / 'work/startup.json').is_file():
            raise RuntimeError('Launch self-test did not produce a report')
        run(app / 'Contents/Resources/python/bin/python3.12', '-I', '-B',
            ROOT / 'packaging/mac_check.py', app, cwd=tmp, timeout=180)
    finally:
        for delay in (1, 2, 4, 8):
            time.sleep(delay)
            if subprocess.call(['hdiutil', 'detach', mount]) == 0:
                break
        else:
            run('hdiutil', 'detach', '-force', mount)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-metal', action='store_true',
                        help='Use runtime shader compilation on Macs without the offline Metal tools')
    args = parser.parse_args()
    arch = platform.machine()
    if sys.platform != 'darwin' or arch != 'arm64':
        raise SystemExit('Run this builder on an Apple Silicon Mac with a native arm64 Python.')
    out = ROOT / 'dist'
    out.mkdir(exist_ok=True)
    filename = f'RayLab-{VERSION}-macOS-{arch}.dmg'
    if (out / filename).exists():
        raise FileExistsError(out / filename)
    with tempfile.TemporaryDirectory(prefix='raylab-') as directory:
        tmp = Path(directory)
        tree = tmp / 'image'
        os.environ.update(MACOSX_DEPLOYMENT_TARGET='14.0', NUMBA_NUM_THREADS='3',
                          OPENBLAS_NUM_THREADS='1', RAYLAB_USER_DIR=str(tmp / '用户 目录'),
                          NUMBA_CACHE_DIR=str(tmp / 'numba'), MPLCONFIGDIR=str(tmp / 'mpl'))
        bundle(tmp, tree / 'RayLab.app', arch, runtime_metal=args.runtime_metal)
        (tree / 'Applications').symlink_to('/Applications')
        dmg = tmp / filename
        run('hdiutil', 'create', '-volname', 'RayLab', '-srcfolder', tree,
            '-fs', 'HFS+', '-format', 'UDZO', dmg)
        verify_image(tmp, dmg)
        checksum = sha256(dmg) + '  ' + filename + '\n'
        print(checksum)
        shutil.move(str(dmg), out / filename)
        (out / (filename + '.sha256')).write_text(checksum, encoding='ascii')


if __name__ == '__main__':
    main()
