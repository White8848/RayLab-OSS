from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from assembly import default_project, material
from assembly_studio import Job
from optimize_export import save_variant
from raylab_ai import project

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class VariantExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.parent = self.root / '保存 结果'
        self.parent.mkdir()
        self.parts = [_box('透光板', (-3, -3, 1), (3, 3, 2))]
        self.cfg = default_project()
        self.cfg.update(axis='+Z', detector=[0., 0., 10.],
                        materials=[material('透光板', 'glass')])
        self.report = {'radius_mm': 2., 'coefficients': [.05, -.03, .02]}

    def test_portable_project_reopens_with_all_external_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            first = src / '光源.csv'
            second = src / 'second' / first.name
            second.parent.mkdir()
            first.write_text('0,1\n90,0\n')
            second.write_text('0,0,0,0,0,1,1\n')
            reference = src / '参考.lts'
            reference.write_bytes(b'LightTools')
            lamp = dict(source=[0., 0., 0.], mcd=[1., 0., 0.], source_mode='rays',
                        ray_flux_lm=1., ray_csv=str(second))
            self.cfg.update(source_mode='angular', angle_csv=str(first),
                            extra_sources=[lamp, lamp], lt_reference={'path': str(reference)})
            before = deepcopy(self.cfg)
            path = save_variant(self.parent, self.cfg, self.parts, self.report)
            self.assertEqual(self.cfg, before)

        self.assertTrue(path.is_absolute())
        self.assertEqual(path.parent.parent, self.parent.resolve())
        self.assertTrue(path.parent.name.startswith('RayLab-曲面-'))
        self.assertEqual(project.read(path.parent / 'surface.json'), self.report)
        doc = project.read(path)
        self.assertEqual(doc['cache'], 'model.npz')
        self.assertTrue(all(not Path(node[k]).is_absolute() for node, k in project.refs(doc)))
        self.assertEqual(len(list(path.parent.glob('*.csv'))), 2)
        job = Job('open', path=path)
        with patch('assembly_studio.warm_view'):
            job.run()
        self.assertIsNone(job.problem, job.problem)
        self.assertEqual(Path(job.cfg['lt_reference']['path']).read_bytes(), b'LightTools')
        for key in ('mesh', 'face_ids', 'bbox'):
            np.testing.assert_array_equal(job.parts[0][key], self.parts[0][key])

    def test_repeated_saves_never_overwrite(self):
        first = save_variant(self.parent, self.cfg, self.parts, self.report)
        second = save_variant(self.parent, self.cfg, self.parts, {'version': 2})
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(project.read(first.parent / 'surface.json'), self.report)
        self.assertEqual(project.read(second.parent / 'surface.json'), {'version': 2})

    def test_failure_leaves_no_partial_variant(self):
        with self.assertRaises(FileNotFoundError):
            save_variant(self.parent, dict(self.cfg, angle_csv=str(self.root / 'missing.csv')),
                         self.parts, self.report)
        with self.assertRaises(ValueError):
            save_variant(self.parent, self.cfg, self.parts, {'invalid': float('nan')})
        with self.assertRaises(ValueError):
            save_variant(self.parent, dict(self.cfg, materials=[material('Other')]),
                         self.parts, self.report)
        self.assertEqual(list(self.parent.iterdir()), [])
