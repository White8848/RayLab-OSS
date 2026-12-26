"""Runnable assembly projects that need no STEP file or CAD installation."""
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app_paths import WORK_DIR
from assembly import default_project, material
from step_loader import save_cache


def _solid(name, front, offset):
    """Extrude a rectangle into the solid, preserving outward winding and face IDs."""
    front = np.asarray(front, dtype=np.float32)
    offset = np.asarray(offset, dtype=np.float32)
    vertices = np.vstack([front, front + offset])
    quads = [[0, 1, 2, 3], [7, 6, 5, 4]]
    for i in range(4):
        j = (i + 1) % 4
        quads.append([i, i + 4, j + 4, j])
    triangles = np.asarray(quads)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    normal = np.cross(front[1] - front[0], front[3] - front[0])
    return dict(
        name=name, mesh=vertices[triangles], face_ids=np.repeat(np.arange(6), 2),
        bbox=np.array([vertices.min(axis=0), vertices.max(axis=0)]),
        volume=float(-normal @ offset),
    )


def _cache(directory, template, part):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / 'model.npz'
        save_cache(path, [part])
        data = path.read_bytes()
    return store_mesh(directory, template, data)


def store_mesh(directory, template, data):
    """Reuse only byte-identical geometry. Never replace an existing project input."""
    for index in count(1):
        path = directory / f'raylab-{template}-{index}.npz'
        try:
            stream = path.open('xb')
        except FileExistsError:
            if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
                return path
            continue
        try:
            with stream:
                stream.write(data)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path


def create_project(template='plate', *, directory=None):
    """Create independent editable settings with a shared, immutable source mesh."""
    cfg = default_project()
    cfg.update(
        led_size=1., mcd=[1000., 1000., 1000.], exponent=1.,
        detector=[0., 20., 0.], width=24., roi=10., pixels=96,
        incident_face=dict(part=0, id=0), rays=500_000, cutoff=1.e-8,
    )
    if template == 'plate':
        # The entrance face is at y=9 mm and faces the source at the origin.
        front = [[-10, 9, -10], [10, 9, -10], [10, 9, 10], [-10, 9, 10]]
        part = _solid('透光平板', front, [0, 2, 0])
        optics = material(part['name'], 'glass')
    elif template == 'mirror':
        # Same geometry and optical setup as examples/mirror.py, also in packaged apps.
        front = [[-8, 8, -8], [-8, 8, 8], [8, -8, 8], [8, -8, -8]]
        part = _solid('45° 反射镜', front, [-1, -1, 0])
        optics = dict(material(part['name'], rho=.9), specular=1.)
        cfg.update(source=[20., 0., 0.], tilt=90., azimuth=180., exponent=47., max_bounces=8)
    else:
        raise ValueError(f'未知工程模板 {template}')
    root = WORK_DIR / 'models' if directory is None else Path(directory)
    cfg.update(cache=str(_cache(root.resolve(), template, part)), materials=[optics])
    return cfg
