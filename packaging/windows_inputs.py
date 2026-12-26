"""Prepare pinned build tools and embedded Python for a clean Windows x64 checkout."""
from pathlib import Path
import subprocess
import tempfile
import zipfile

from stage import PYTHON_SHA256, ROOT, digest


PYPI = 'https://files.pythonhosted.org/packages/'
OPTIX = 'fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd'  # NVIDIA/optix-dev v9.0.0
# Download URL, SHA-256, subtree to retain (None keeps the zip), destination.
INPUTS = (
    ('https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip',
     PYTHON_SHA256, None, 'work/release/python-embed.zip'),
    (f'https://codeload.github.com/NVIDIA/optix-dev/zip/{OPTIX}',
     '45455400fedbc8b894a0fdf81474431369a7d8637be3a86c217351d8bee4316d',
     f'optix-dev-{OPTIX}', 'vendor/optix'),
    (PYPI + '30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/'
     'nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl',
     'c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8',
     'nvidia/cuda_runtime', 'vendor/nvidia/cuda_runtime'),
    (PYPI + '45/51/52a3d84baa2136cc8df15500ad731d74d3a1114d4c123e043cb608d4a32b/'
     'nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-win_amd64.whl',
     '7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909',
     'nvidia/cuda_nvrtc', 'vendor/nvidia/cuda_nvrtc'),
    (PYPI + 'e0/0c/66f4710aedf5544e15779ff9c6e770322986e15daf9299b1a4df0be19e09/'
     'ziglang-0.13.0-py3-none-win_amd64.whl',
     'b64b2aa936ebbfeecfbb2611df331a5474edebe1246b98c2f56d6ae4d58b71fc',
     'ziglang', 'work/compiler/ziglang'),
)


def prepare():
    for _, _, _, name in INPUTS:
        target = ROOT / name
        if target.resolve() != target or target.exists():
            raise FileExistsError(f'Use a clean checkout for {target}')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for url, expected, subtree, name in INPUTS:
            print(f'Preparing {name}', flush=True)
            archive = Path(tmp) / url.rsplit('/', 1)[-1]
            subprocess.run(['curl', '--disable', '--fail', '--location', '--proto', '=https',
                            '--silent', '--show-error', '--retry', '3', '--max-time', '300',
                            '--output', archive, url], check=True)
            if digest(archive) != expected:
                raise ValueError(f'Unexpected SHA-256 for {archive.name}')
            if subtree is not None:
                with zipfile.ZipFile(archive) as z:
                    for member in z.namelist():
                        if member.startswith(subtree + '/'):
                            z.extract(member, tmp)
            dest = Path(tmp) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / subtree if subtree else archive).rename(dest)

        for required in ('work/compiler/ziglang/zig.exe', 'vendor/optix/include/optix_stubs.h',
                         'vendor/nvidia/cuda_runtime/include/cuda.h',
                         'vendor/nvidia/cuda_nvrtc/bin/nvrtc-builtins64_128.dll',
                         'vendor/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll'):
            if not (Path(tmp) / required).is_file():
                raise FileNotFoundError(required)
        for _, _, _, name in INPUTS:
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / name).rename(target)


if __name__ == '__main__':
    prepare()
