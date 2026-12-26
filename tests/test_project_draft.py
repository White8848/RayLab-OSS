"""Blank desktop documents stay separate from the assembly format."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import assembly
from project_draft import attach_model, blank_project, is_draft, validate_draft
from raylab_ai import schema
from step_loader import save_cache

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class ProjectDraftTests(unittest.TestCase):
    def test_blank_roundtrip_is_not_a_solver_project(self):
        draft = blank_project()
        self.assertFalse(is_draft(None))
        self.assertFalse(is_draft(assembly.default_project()))
        self.assertTrue(is_draft(draft))
        self.assertEqual((draft['cache'], draft['materials']), ('', []))
        draft.update(mcd=[0, 0, 0], camera=dict(enabled=True, distance=45), auto_mode='adaptive')
        loaded = json.loads(json.dumps(draft))
        validate_draft(loaded)
        self.assertEqual(loaded, draft)
        with self.assertRaises(ValueError):
            schema.validate(loaded, 'project')
        del loaded['draft']
        with self.assertRaises(ValueError):
            schema.validate(loaded, 'project')
        with self.assertRaises(ValueError):
            assembly.validate(loaded, [])

    def test_rejects_missing_fields_and_bad_editor_values(self):
        for key in blank_project():
            cfg = blank_project()
            del cfg[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                validate_draft(cfg)
        for values in (
            dict(draft=1), dict(axis='X'), dict(seed=True), dict(pixels=10.0),
            dict(width=0), dict(roi=-2), dict(angle=0), dict(cutoff=1),
            dict(led_size=float('inf')), dict(detector=[0, float('nan'), 0]),
            dict(source=[0, 10**400, 0]), dict(mcd=[1, 2]), dict(source_mode='unknown'),
            dict(extra_sources=[dict(source=[0, 0, 0])]), dict(camera=dict(enabled=1)),
            dict(camera=dict(distance=1, focal=2)), dict(auto_min=10, auto_max=9),
            dict(auto_mode='unknown'), dict(extra_sources='bad'), dict(typo=True),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_draft(dict(blank_project(), **values))

    def test_rejects_mesh_and_face_dependencies(self):
        for values in (
            dict(cache='mesh.npz'), dict(materials=[assembly.material('plate')]),
            dict(roi_face={'part': 0, 'id': 2}), dict(roi_mode='face'),
            dict(incident_face={'part': 0, 'id': 2}), dict(watch_faces=[]),
            dict(contacts=[]), dict(source_medium=0),
            dict(extra_sources=[dict(source=[0, 0, 0], mcd=[1, 1, 1], enabled=False, source_medium=0)]),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_draft(dict(blank_project(), **values))

    def test_photometry_uses_the_resolved_input_path(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / '配光.csv'
        path.write_text('0,1\n90,0\n', encoding='utf-8')
        cfg = dict(blank_project(), source_mode='angular', angle_csv=str(path))
        validate_draft(cfg)
        path.unlink()
        with self.assertRaises(ValueError):
            validate_draft(cfg)


class ModelAttachmentTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / '模型.npz'
        save_cache(path, [_box('plate', (10, 20, 30), (14, 26, 38))])
        self.imported = assembly.import_project(path)

    def test_model_attachment_cannot_promote_an_empty_assembly(self):
        with self.assertRaises(ValueError):
            attach_model(blank_project(), assembly.default_project())

    def test_import_preserves_edits_and_uses_default_model_fit(self):
        draft = dict(blank_project(), rays=321, mcd=[1, 2, 3], camera=dict(enabled=True))
        before = deepcopy((draft, self.imported))
        cfg = attach_model(draft, self.imported)
        self.assertNotIn('draft', cfg)
        for key in ('cache', 'materials', 'source', 'detector', 'width', 'roi'):
            self.assertEqual(cfg[key], self.imported[key])
        for key in ('rays', 'mcd', 'camera', 'cutoff', 'exponent'):
            self.assertEqual(cfg[key], draft[key])
        schema.validate(cfg, 'project')
        assembly.validate(cfg, assembly.get_parts(cfg))
        cfg['materials'][0]['kind'] = 'glass'
        self.assertEqual((draft, self.imported), before)

    def test_array_keeps_all_positions_including_first_lamp_at_origin(self):
        draft = dict(blank_project(), extra_sources=[dict(source=[3, 0, 0], mcd=[0, 2, 1])])
        cfg = attach_model(draft, self.imported)
        self.assertEqual(cfg['source'], draft['source'])
        self.assertEqual(cfg['extra_sources'], draft['extra_sources'])
        cfg['extra_sources'][0]['source'][0] = 5
        self.assertEqual(draft['extra_sources'][0]['source'][0], 3)

    def test_all_axes_fit_both_sides_of_an_off_center_model(self):
        for axis in ('+X', '-X', '+Y', '-Y', '+Z', '-Z'):
            with self.subTest(axis=axis):
                cfg = attach_model(dict(blank_project(), axis=axis), self.imported)
                assembly.validate(cfg, assembly.get_parts(cfg))
                for i, (low, high) in enumerate(((10, 14), (20, 26), (30, 38))):
                    a, b = cfg['source'][i], cfg['detector'][i]
                    if axis[1] == 'XYZ'[i]:
                        if axis[0] == '-':
                            a, b = b, a
                        self.assertLess(a, low)
                        self.assertGreater(b, high)
                    else:
                        self.assertEqual(a, (low + high) / 2)
                        self.assertEqual(b, a)

    def test_custom_positions_and_screen_size_override_automatic_placement(self):
        settings = dict(axis='-Z', source=[1, 0, 50], detector=[2, 9, -1], width=20, roi=3)
        cfg = attach_model(dict(blank_project(), **settings), self.imported)
        for key in settings:
            self.assertEqual(cfg[key], settings[key])
        for key, value in (('width', 2), ('roi', 25)):
            cfg = attach_model(dict(blank_project(), **{key: value}), self.imported)
            self.assertEqual(cfg[key], value)
            assembly.validate(cfg, assembly.get_parts(cfg))
