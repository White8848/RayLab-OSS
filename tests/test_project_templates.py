"""Verify the built-in projects through the same file and solver APIs as the app."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from assembly import simulate
from project_templates import create_project
from raylab_ai import project


class ProjectTemplateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / '工程 目录'
        self.enterContext(patch('project_templates.WORK_DIR', self.root))

    def test_templates_reopen_with_relative_mesh_and_trace_on_cpu(self):
        for template, volume in [('plate', 800.), ('mirror', 512.)]:
            with self.subTest(template=template):
                cfg = create_project(template)
                file = self.root / (template + '.json')
                relative = str(Path(cfg['cache']).relative_to(file.parent))
                project.write(file, dict(cfg, cache=relative))
                reopened = project.open_flat(file, desktop=True)
                self.assertEqual(reopened, cfg)
                part, = project.check(reopened)
                self.assertEqual(part['volume'], volume)
                np.testing.assert_array_equal(part['face_ids'], np.repeat(np.arange(6), 2))
                a, b, c = part['mesh'].transpose(1, 0, 2)
                normals = np.cross(b - a, c - a)
                self.assertTrue(((a - part['bbox'].mean(axis=0)) * normals).sum(axis=1).min() > 0)
                result = simulate(dict(reopened, backend='cpu', cpu_threads=1, rays=20_000))
                self.assertEqual(result['compute_backend'], 'cpu')
                self.assertGreater(result['incident_flux'], 0.)
                self.assertGreater(result['captured'], 0.)
                self.assertGreater(result['metrics']['mean'], 0.)

    def test_settings_independent_and_only_identical_mesh_reused(self):
        original = create_project(directory=self.root)
        source = Path(original['cache'])
        self.assertEqual(source.parent, self.root.resolve())
        original['materials'][0]['ior'] = 2.
        original['source'][0] = 12.
        second = create_project(directory=self.root)
        self.assertEqual(second['cache'], str(source))
        self.assertEqual(second['materials'][0]['ior'], 1.5)
        self.assertEqual(second['source'][0], 0.)
        # Simulate another file taking the template's name, even with matching size.
        other = b'x' * source.stat().st_size
        source.write_bytes(other)
        fresh = create_project(directory=self.root)
        self.assertNotEqual(fresh['cache'], str(source))
        self.assertEqual(source.read_bytes(), other)
        project.check(fresh)
        self.assertEqual(fresh, create_project(directory=self.root))

    def test_unknown_template_has_no_file_side_effects(self):
        with self.assertRaisesRegex(ValueError, '未知工程模板'):
            create_project('missing')
        self.assertFalse(self.root.exists())
