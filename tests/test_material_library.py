"""Material interchange and import conflict policies, independent of any open project."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from material_library import _library_data, _optics, load_library, merge_library, save_library
from project_templates import create_project
from raylab_ai import schema


class MaterialLibraryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.json = root / '个人材料.json'
        self.csv = root / '光学 材料.CSV'
        self.materials = {
            '磨砂, "A"': dict(kind='glass', ior=1.490123456789, mu_s=3.7, loading=1.5, g=-.35,
                           spectral={'R': {'ior': 1.44, 'loading': 0}, 'G': {'g': -.125}, 'B': {'mu_s': 0}}),
            '反射层': dict(kind='opaque', rho=.73, specular=.01, roughness=7.5,
                         spectral={'R': {'rho': 0.}}, curve=[[0, 1], [30, .5], [90, 0]]),
            '忽略': dict(kind='ignore'),
        }

    def test_legacy_sparse_json_and_csv_round_trip(self):
        self.json.write_text(json.dumps(dict(format='RayLab.materials/1', materials=self.materials)),
                             encoding='utf-8-sig')
        expected = _library_data(self.materials)
        self.assertEqual(load_library(self.json), expected)
        save_library(self.csv, load_library(self.json))
        self.assertTrue(self.csv.read_bytes().startswith(b'\xef\xbb\xbf'))
        with self.csv.open(encoding='utf-8-sig', newline='') as file:
            rows = list(csv.DictReader(file))
        self.assertNotIn('来源编号', rows[0])
        self.assertEqual(rows[1]['材料类型'], '不透光')
        self.assertEqual(rows[1]['G 半球反射率'], '')
        self.assertEqual(float(rows[1]['R 半球反射率']), 0.)
        self.assertEqual(load_library(self.csv), expected)
        save_library(self.json, load_library(self.csv))
        self.assertEqual(json.loads(self.json.read_bytes())['format'], 'RayLab.materials/1')
        self.assertEqual(load_library(self.json), expected)

    def test_reference_mixed_library_round_trip_and_conflict(self):
        ref = dict(id='pmma-mitsubishi', rgb_nm=[630, 530, 460])
        selected = dict(kind='glass', optical_ref=ref, spectral={'R': {'ior': 1.49086}})
        old = {'PMMA': dict(kind='glass', ior=1.5)}
        entries = merge_library(old, {'PMMA': selected}, 'copy')
        copy = entries['PMMA (2)']['optical_ref']
        self.assertNotIn('optical_ref', entries['PMMA'])
        self.assertEqual(copy, ref)
        ref['rgb_nm'][0] = 650
        self.assertEqual(copy['rgb_nm'], [630, 530, 460])
        save_library(self.json, entries)
        save_library(self.csv, load_library(self.json))
        self.assertEqual(load_library(self.csv), entries)
        with self.csv.open(encoding='utf-8-sig', newline='') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]['来源编号'], '')
        self.assertEqual(rows[1]['来源编号'], copy['id'])
        self.assertEqual(rows[1]['R 波长 (nm)'], '630')

    def test_reference_csv_headers_and_missing_cells(self):
        header = 'name,kind,source_id,R_nm,G_nm,B_nm\n'
        self.csv.write_text(header + 'A,glass,-future-id,700,530,400\nB,glass,,,,', 'utf8')
        entries = load_library(self.csv)
        self.assertEqual(entries['A']['optical_ref'], dict(id='-future-id', rgb_nm=[700, 530, 400]))
        self.assertNotIn('optical_ref', entries['B'])
        save_library(self.csv, entries)
        self.assertIn("'-future-id", self.csv.read_text('utf-8-sig'))
        self.assertEqual(load_library(self.csv), entries)
        for values in ('x,630,530,', ',630,530,460', 'x,630.5,530,460', 'x,701,530,460', '../x,630,530,460'):
            self.csv.write_text(header + 'A,glass,' + values, 'utf8')
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'CSV 第 2 行'):
                load_library(self.csv)

    def test_project_and_library_validate_reference_identically(self):
        project = create_project(directory=self.json.parent)
        source = dict(id='a' * 60, rgb_nm=[700, 400, 400])
        project['materials'][0]['optical_ref'] = source
        schema.validate(project, 'project')
        self.assertEqual(_optics(project['materials'][0])['optical_ref'], source)
        for bad in (None, {}, dict(source, url='x'), {'id': 'x'}, {'rgb_nm': source['rgb_nm']},
                    *(dict(source, id=v) for v in ('', 'a' * 61, 'abc\n', 'A', 'https://x', True)),
                    *(dict(source, rgb_nm=v) for v in ([630, 530], [630, 530, 460, 450],
                                                       [630., 530, 460], [True, 530, 460],
                                                       [630, 530, 399], [701, 530, 460]))):
            with self.subTest(ref=bad):
                project['materials'][0]['optical_ref'] = bad
                with self.assertRaises(ValueError):
                    schema.validate(project, 'project')
                with self.assertRaises(ValueError):
                    _library_data({'A': dict(kind='glass', optical_ref=bad)})

    def test_excel_name_escaping_is_reversible(self):
        names = ['=1+2', '+a', '-b', '@SUM(1)', "'=1+2", "'quoted", '＋x', '＝a', '＠b', '－z']
        save_library(self.csv, {name: dict(kind='opaque') for name in names})
        with self.csv.open(encoding='utf-8-sig', newline='') as file:
            escaped = [r['材料名称'] for r in csv.DictReader(file)]
        self.assertEqual(escaped, ["'" + n for n in names])
        self.assertEqual(list(load_library(self.csv)), names)

    def test_maximum_curve_survives_spreadsheet_cell_limit(self):
        points = [[90 * i / 4095, 1.2345678901234567e-72] for i in range(4096)]
        self.materials['反射层']['curve'] = points
        save_library(self.csv, self.materials)
        with self.csv.open(encoding='utf-8-sig', newline='') as file:
            self.assertTrue(all(len(s) < 32767 for row in csv.reader(file) for s in row))
        self.assertEqual(load_library(self.csv), _library_data(self.materials))

    def test_csv_can_be_authored_by_hand(self):
        self.csv.write_text('name,kind,ior,R_ior,B_mu_a\n透明,glass,1.51,1.48,0\n', encoding='utf-8')
        data = load_library(self.csv)['透明']
        self.assertEqual(data['ior'], 1.51)
        self.assertEqual(data['spectral'], {'R': {'ior': 1.48}, 'B': {'mu_a': 0.}})
        self.csv.write_text('材料类型,材料名称\n忽略,外壳\n', encoding='utf-8-sig')
        self.assertEqual(load_library(self.csv)['外壳']['kind'], 'ignore')

    def test_reject_duplicates_unknown_fields_bad_units_and_invalid_values(self):
        for doc in (
            '{"a":{"kind":"glass"},"a":{"kind":"ignore"}}',
            '{"a":{"kind":"glass","ior":1.2,"ior":1.3}}',
            '{"a":{"kind":"opaque","rho":NaN}}',
            '{"a":{"kind":"opaque","rho":true}}',
            '{"a":{"kind":"opaque","surfaces":[]}}',
            '{"a":{"kind":"opaque","spectral":{"R":{"ior":0.5}}}}',
        ):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                self.json.write_text('{"format":"RayLab.materials/1","materials":' + doc + '}', encoding='utf-8')
                load_library(self.json)
        for text in (
            'name,kind\nA,opaque\nA,opaque',
            'name,kind,材料类型\nA,glass,glass',
            'name,kind,mu_s (m^-1)\nA,glass,12',
            'name,kind,rho\nA,opaque,2',
            'name,kind,R_mu_s\nA,glass,inf',
            'name,kind,curve\nA,glass,"[[15,1],[10,0]]"',
            'name,kind,ior\nA,glass,1.5\nB,glass,1.5,3',
            'name,kind\n"broken,glass',
            'name\nA',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'CSV 第'):
                self.csv.write_text(text, encoding='utf-8')
                load_library(self.csv)

    def test_atomic_validation_and_part_independence(self):
        source = dict(self.materials['反射层'], name='镜面 1', surfaces=[{}], parent=-1)
        extracted = _optics(source)
        self.assertEqual(extracted, _optics(self.materials['反射层']))
        extracted['curve'][0][1] = 0.
        self.assertEqual(source['curve'][0][1], 1.)
        for path in (self.json, self.csv, self.json.with_suffix('.step')):
            path.write_bytes(b'original')
            with self.assertRaises(ValueError):
                save_library(path, dict(self.materials, invalid=source))
            self.assertEqual(path.read_bytes(), b'original')
        with self.assertRaises(ValueError):
            save_library(self.json.with_suffix('.step'), self.materials)

    def test_merge_reserves_original_incoming_and_generated_names(self):
        long = '玻' * 80
        old = {'A': dict(kind='opaque'), long: dict(kind='glass')}
        incoming = {'A': dict(kind='glass'), 'A (2)': dict(kind='ignore'), long: dict(kind='opaque')}
        before = deepcopy((old, incoming))
        self.assertEqual(merge_library(old, incoming, 'skip')['A']['kind'], 'opaque')
        self.assertEqual(merge_library(old, incoming, 'replace')['A']['kind'], 'glass')
        merged = merge_library(old, incoming, 'copy')
        self.assertEqual(merged['A (2)']['kind'], 'ignore')
        self.assertEqual(merged['A (3)']['kind'], 'glass')
        self.assertEqual(merged[long[:76] + ' (2)']['kind'], 'opaque')
        merged['A']['kind'] = 'ignore'
        self.assertEqual((old, incoming), before)
        with self.assertRaises(ValueError):
            merge_library(old, incoming, 'unknown')
