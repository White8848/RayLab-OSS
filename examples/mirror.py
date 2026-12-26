"""Build a portable 45° mirror project without a CAD file."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assembly import default_project, material
from raylab_ai import project
from step_loader import save_cache


def mirror():
    # Face 0 lies on x + y = 0. Its outward normal (+1, +1, 0) turns -X into +Y.
    front = np.array([[-8, 8, -8], [-8, 8, 8], [8, -8, 8], [8, -8, -8]], dtype=np.float32)
    vertices = np.vstack([front, front - [1, 1, 0]])
    quads = [[0, 1, 2, 3], [7, 6, 5, 4]]
    for i in range(4):
        j = (i + 1) % 4
        quads.append([i, i + 4, j + 4, j])
    triangles = np.array(quads)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return dict(
        name='45° Mirror',
        mesh=vertices[triangles],
        face_ids=np.repeat(np.arange(6), 2),
        bbox=np.array([vertices.min(axis=0), vertices.max(axis=0)]),
        volume=512.,  # 16√2 × 16 × √2 mm³
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New project directory')
    out = parser.parse_args().output
    part = mirror()
    coating = material(part['name'], rho=0.9)
    coating['specular'] = 1.
    cfg = default_project()
    cfg.update(
        cache='model.npz', materials=[coating],
        source=[20., 0., 0.], tilt=90., azimuth=180., led_size=1.,
        mcd=[1000., 1000., 1000.], exponent=47.,
        axis='+Y', detector=[0., 20., 0.], width=24., roi=10.,
        incident_face=dict(part=0, id=0),
        rays=500_000, seed=42, pixels=96, max_bounces=8,
    )
    project.check(cfg, [part])
    out.mkdir(parents=True, exist_ok=False)
    save_cache(out / cfg['cache'], [part])
    project.write(out / 'project.json', cfg)
    print(out / 'project.json')


if __name__ == '__main__':
    main()
