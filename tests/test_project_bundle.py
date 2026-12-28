"""Single-file projects keep all solver inputs and reject incomplete archives."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from assembly import simulate
from project_bundle import FORMAT, copy_inputs, read_bundle, write_bundle
from project_templates import create_project
from raylab_ai import project


class ProjectBundleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.package = self.root / '工程.raylab'
        self.work = self.root / 'work'
        self.work.mkdir()

    def test_portable_inputs_and_results_after_sources_disappear(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            cfg = create_project(directory=src)
            curve = src / '灯.csv'
            curve.write_bytes(b'0,1\n90,0\n')
            rays = src / 'second' / curve.name
            rays.parent.mkdir()
            rays.write_bytes(b'0,0,0,0,1,0,1\n')
            ref = src / '参考.LTS'
            ref.write_bytes(b'LightTools reference')
            lamp = dict(source=[0., 0., 0.], mcd=[1., 0., 0.], source_mode='rays',
                        ray_flux_lm=1., ray_csv=str(rays))
            cfg.update(backend='cpu', cpu_threads=1, rays=2500, source_mode='angular',
                       angle_csv=str(curve), lt_reference=dict(path=str(ref)), extra_sources=[lamp, lamp])
            expected = simulate(cfg)
            before = deepcopy(cfg)
            write_bundle(self.package, cfg)
            self.assertEqual(before, cfg)
            with ZipFile(self.package) as archive:
                self.assertIsNone(archive.testzip())
                doc = json.loads(archive.read('project.json'))
                self.assertEqual(doc['cache'], 'model.npz')
                self.assertEqual(len([n for n in archive.namelist() if n.endswith('.csv')]), 2)
                for node, key in project.refs(doc):
                    self.assertIn(node[key], archive.namelist())
                    self.assertEqual(Path(node[key]).name, node[key])

        loaded = read_bundle(self.package, self.work)
        project.check(loaded)
        self.assertEqual(loaded['extra_sources'][0]['ray_csv'], loaded['extra_sources'][1]['ray_csv'])
        self.assertEqual(Path(loaded['lt_reference']['path']).read_bytes(), b'LightTools reference')
        actual = simulate(loaded)
        for name in ('luminance', 'incident_grids', 'channel_budget'):
            np.testing.assert_array_equal(expected[name], actual[name])
        # An AI export stays usable as an ordinary JSON directory, including the LTS file.
        exported, _ = project.compile_project(loaded, {}, {}, {}, self.root / 'AI')
        self.assertEqual(Path(exported['lt_reference']['path']).read_bytes(), b'LightTools reference')

    def test_io_failure_preserves_previous_archive_and_rolls_back_copies(self):
        cfg = create_project(directory=self.root)
        write_bundle(self.package, cfg)
        saved = self.package.read_bytes()
        before = set(self.root.iterdir())
        with self.assertRaises(OSError), patch.object(ZipFile, 'write', side_effect=OSError('disk full')):
            with copy_inputs(dict(cfg), self.work):
                write_bundle(self.package, dict(cfg, rays=123))
        self.assertEqual(self.package.read_bytes(), saved)
        self.assertEqual(set(self.root.iterdir()), before)
        self.assertEqual(list(self.work.iterdir()), [])
        with self.assertRaises(FileNotFoundError):
            with copy_inputs(dict(cfg, lt_reference=dict(path='missing.lts')), self.work):
                self.fail('missing dependency')
        self.assertEqual(list(self.work.iterdir()), [])

    def test_rejects_external_references_missing_data_and_unknown_versions(self):
        cfg = dict(create_project(directory=self.root), cache='model.npz')
        for field, value, files in [
            ('cache', '../outside.npz', ['../outside.npz']),
            ('cache', 'model.npz', []),
            ('cache', 'model.npz', ['model.npz', '../outside.npz']),
            ('angle_csv', r'..\other.csv', ['model.npz']),
            ('lt_reference', dict(path=str(self.root / 'other.lts')), ['model.npz']),
            ('extends', '../recipe.json', ['model.npz']),
            ('format', 'RayLab.project/2', ['model.npz']),
        ]:
            with self.subTest(field=field, value=value, files=files):
                doc = dict(cfg, **{field: value})
                with ZipFile(self.package, 'w') as archive:
                    archive.writestr('manifest.json', json.dumps(dict(format=doc.pop('format', FORMAT))))
                    archive.writestr('project.json', json.dumps(doc))
                    for name in files:
                        archive.writestr(name, b'invalid')
                with self.assertRaises(ValueError):
                    read_bundle(self.package, self.work)
                self.assertEqual(list(self.work.iterdir()), [])
                self.assertFalse((self.root / 'outside.npz').exists())
