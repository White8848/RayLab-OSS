"""Assemble a fresh Windows distribution from tracked source and pinned downloads."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PYTHON_SHA256 = '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
NATIVE = (
    'native/raylab.ico', 'native/rl_cpu_v3.dll', 'native/rayoptix.dll',
    'native/assembly.ptx', 'native/assembly_cuda.ptx', 'native/optix.ptx',
    'native/cuda.ptx', 'RayLab.exe',
)
EXCLUDED = {'.npz', '.npy', '.stl', '.step', '.stp', '.mesh', '.lts', '.ies',
            '.csv', '.pdf', '.pdb', '.lib', '.whl', '.pyc', '.log'}


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def include(p):
    if p.suffix.lower() in EXCLUDED or {'tests', 'test', 'sample_data', '__pycache__'} & set(p.parts):
        return False
    if p.parts[0].endswith('.data'):
        return False
    if p.parts[0] == 'PyQt5':
        if len(p.parts) == 2:
            return p.name in {'__init__.py', 'QtCore.pyd', 'QtGui.pyd', 'QtSvg.pyd',
                              'QtWidgets.pyd', 'QtPrintSupport.pyd', 'sip.cp312-win_amd64.pyd'}
        if p.parts[1:3] == ('Qt5', 'bin'):
            return p.name in {'Qt5Core.dll', 'Qt5Gui.dll', 'Qt5Svg.dll', 'Qt5Widgets.dll',
                              'Qt5PrintSupport.dll', 'concrt140.dll', 'msvcp140.dll',
                              'msvcp140_1.dll', 'msvcp140_2.dll', 'libEGL.dll', 'libGLESv2.dll',
                              'vcruntime140.dll', 'vcruntime140_1.dll', 'd3dcompiler_47.dll'}
        if p.parts[1:3] == ('Qt5', 'plugins'):
            return p.parts[3] in {'platforms', 'iconengines', 'imageformats', 'styles', 'printsupport'} and p.name != 'qwebgl.dll'
        return False
    return True


def stage(inputs, out):
    runtime = out / 'runtime'
    packages = runtime / 'Lib/site-packages'
    embedded = inputs / 'python-embed.zip'
    if digest(embedded) != PYTHON_SHA256:
        raise ValueError('Unexpected embedded CPython archive')
    expected = {line.split('sha256:')[1] for line in (ROOT / 'packaging/wheels.lock').read_text().splitlines()}
    wheels = sorted((inputs / 'wheels').glob('*.whl'))
    if {digest(w) for w in wheels} != expected or len(wheels) != len(expected):
        raise ValueError('Wheel directory must match the lock file exactly')
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(embedded) as archive:
        archive.extractall(runtime)
    (runtime / 'python312._pth').write_text('python312.zip\n.\nLib/site-packages\n..\n', encoding='ascii')
    for whl in wheels:
        with zipfile.ZipFile(whl) as archive:
            for entry in archive.infolist():
                name = PurePosixPath(entry.filename)
                if not entry.is_dir() and include(name):
                    archive.extract(entry, packages)
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf8').split('\0')
    for rel in [*files, *NATIVE]:
        p = PurePosixPath(rel)
        if (rel in NATIVE or rel in ('LICENSE', 'THIRD_PARTY.md')
                or (p.suffix == '.py' and p.parent.as_posix() in ('.', 'raylab_ai'))
                or (p.parent.as_posix() == 'ai/schemas' and p.name.endswith('.schema.json'))):
            dest = out / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / p, dest)
    shutil.copyfile(ROOT / 'packaging/wheels.lock', out / 'runtime/wheels.lock')
    items = sorted(out.rglob('*'), reverse=True)
    manifest = []
    for item in items:
        rel = str(item.relative_to(out))
        if item.suffix.lower() in EXCLUDED or any(c in rel for c in '$"\n\r*?'):
            raise ValueError(rel)
        op = 'RMDir' if item.is_dir() else 'Delete'
        manifest.append(f'{op} "$INSTDIR\\{rel}"')
    (out.parent / 'remove-files.nsh').write_text('\n'.join(manifest)+'\n', encoding='utf-8-sig')
    print(sum(p.is_file() for p in items), 'files,', sum(p.stat().st_size for p in items if p.is_file()), 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path, help='Directory with python-embed.zip and wheels/')
    parser.add_argument('out', type=Path, help='New staging directory')
    args = parser.parse_args()
    stage(args.inputs.resolve(), args.out.resolve())
