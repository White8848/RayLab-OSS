"""Single-file desktop projects. The solver still uses ordinary files and JSON."""

from contextlib import contextmanager
from itertools import count
import os
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED

from project_draft import is_draft
from raylab_ai import project


FORMAT = 'RayLab.project/1'
MAX_SETTINGS = 64 * 1024 * 1024
INPUT_NAME = re.compile(r'input-[0-9]+\.(csv|txt|dat|ies|lts)')


def project_files(cfg):
    for node, key in project.refs(cfg):
        if key != 'cache' or not is_draft(cfg):
            yield node, key


def _check_name(key, name):
    if key == 'cache':
        valid = name == 'model.npz'
    else:
        valid = (isinstance(name, str) and INPUT_NAME.fullmatch(name)
                 and name.endswith('.lts') == (key == 'path'))
    if not valid:
        raise ValueError('工程包中的文件引用无效，请检查网格、光源或 LightTools 参考文件。')


def _read_json(archive, name, limit):
    info = archive.getinfo(name)
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ValueError(f'工程包中的 {name} 压缩格式无效。')
    if info.file_size > limit:
        raise ValueError(f'工程包中的 {name} 过大。')
    return project.parse(archive.read(name).decode('utf-8-sig'))


def read_bundle(path, directory):
    """Only copy expected regular data into a fresh private directory."""
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(set(names)) != len(names):
                raise ValueError('工程包中存在重名文件。')
            if _read_json(archive, 'manifest.json', 4096) != dict(format=FORMAT):
                raise ValueError('不支持此 RayLab 工程包版本。')
            doc = _read_json(archive, 'project.json', MAX_SETTINGS)
            if not isinstance(doc, dict) or 'extends' in doc or not isinstance(doc.get('cache'), str):
                raise ValueError('工程包中缺少有效的工程参数。')
            inputs = set()
            for node, key in project_files(doc):
                name = node[key]
                _check_name(key, name)
                inputs.add(name)
                node[key] = str(directory / name)
            if set(names) != inputs | {'manifest.json', 'project.json'}:
                raise ValueError('工程包中的文件与工程引用不一致。')
            for name in inputs:
                info = archive.getinfo(name)
                # Assets are stored verbatim. Bound disk use by the input archive size.
                if info.compress_type != ZIP_STORED or info.file_size != info.compress_size:
                    raise ValueError('工程包中的数据文件格式无效。')
                with archive.open(info) as src, (directory / name).open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            return doc
    except (BadZipFile, KeyError, AttributeError, TypeError) as exc:
        raise ValueError('无法读取 .raylab 工程，文件不完整或已损坏。') from exc


def bundle_document(cfg):
    """Map solver paths to unique, platform-independent ZIP member names."""
    # JSON round-trip also separates repeated references to the same lamp object.
    doc = project.parse(project.encode(cfg))
    inputs = {}
    numbers = count(1)
    for node, key in project_files(doc):
        src = Path(node[key])
        if src not in inputs:
            inputs[src] = 'model.npz' if key == 'cache' else f'input-{next(numbers)}{src.suffix.lower()}'
        _check_name(key, inputs[src])
        node[key] = inputs[src]
    return doc, inputs


def write_bundle(path, cfg):
    """Publish a complete archive in one replace, including on Windows."""
    doc, inputs = bundle_document(cfg)
    settings = project.encode(doc, 2).encode('utf-8')
    if len(settings) > MAX_SETTINGS:
        raise ValueError('工程参数超过 64 MiB，无法保存为 .raylab。')
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp, ZipFile(tmp, 'w', strict_timestamps=False) as archive:
            archive.writestr('manifest.json', project.encode(dict(format=FORMAT)))
            archive.writestr('project.json', settings, compress_type=ZIP_DEFLATED)
            for src, name in inputs.items():
                if not src.is_file():
                    raise FileNotFoundError(f'找不到工程引用的文件：{src}')
                archive.write(src, name)
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def check_mesh(path, parts):
    """An imported NPZ can change on disk before the first Save As."""
    import numpy as np
    from step_loader import load_cache

    mesh = load_cache(path)
    if len(mesh) != len(parts) or any(
        not np.array_equal(a.get(key), b.get(key))
        for a, b in zip(mesh, parts)
        for key in ('name', 'mesh', 'face_ids', 'bbox', 'volume')
    ):
        raise ValueError('磁盘上的网格与当前模型不一致。请恢复网格或重新导入后再保存。')


@contextmanager
def copy_inputs(doc, directory, *, only_from=None):
    """Snapshot external inputs on save, or persist unpacked inputs for JSON.

    The caller supplies a working copy of the document. Retarget live snapshots
    only after the entire save succeeds. Never overwrite an unrelated file.
    """
    moved = {}
    created = []
    numbers = count(1)
    try:
        for node, key in project_files(doc):
            src = Path(node[key])
            if src.parent == directory or (only_from is not None and src.parent != only_from):
                continue
            if not src.is_file():
                raise FileNotFoundError(f'找不到工程引用的文件：{src}')
            if str(src) not in moved:
                prefix = 'model' if key == 'cache' else 'input'
                for i in numbers:
                    target = directory / f'raylab-{prefix}-{i}{src.suffix.lower()}'
                    try:
                        stream = target.open('xb')
                    except FileExistsError:
                        continue
                    created.append(target)
                    with stream, src.open('rb') as source:
                        shutil.copyfileobj(source, stream, 1024 * 1024)
                    moved[str(src)] = str(target)
                    break
            node[key] = moved[str(src)]
        yield moved
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
