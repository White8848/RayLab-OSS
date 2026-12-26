"""Offline contour I/O tests. Local coordinates and lengths are in millimetres."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from contour_io import MAX_POINTS, normalize_contour, read_contour, write_contour


def area(p):
    q = np.roll(p, -1, axis=0)
    return .5 * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()


def line(x, y, x1, y1):
    return [(0, 'LINE'), (10, x), (20, y), (11, x1), (21, y1)]


class ContourTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def dxf(self, *entities, units=4):
        header = [(0, 'SECTION'), (2, 'HEADER'), (9, '$INSUNITS'), (70, units), (0, 'ENDSEC')]
        tags = header + [(0, 'SECTION'), (2, 'ENTITIES')] + sum(entities, [])
        tags += [(0, 'ENDSEC'), (0, 'EOF')]
        file = self.root / '截面.DXF'
        file.write_text(''.join(f'{k:3}\n{v}\n' for k, v in tags), encoding='ascii')
        return read_contour(file)

    def test_concave_polygon_duplicate_vertices_and_winding(self):
        p = np.array([(0, 0), (0, 2), (0, 4), (1, 4), (1, 1), (1, 1),
                      (3, 1), (3, 0), (0, 0)], dtype=float)
        original = p.copy()
        q = normalize_contour(p)
        np.testing.assert_array_equal(p, original)
        self.assertEqual(area(q), 6.)
        self.assertEqual(q.shape, (6, 2))
        np.testing.assert_array_equal(normalize_contour(q), q)
        np.testing.assert_array_equal(normalize_contour(p + 1.e8), q + 1.e8)

    def test_reject_non_simple_and_invalid_points(self):
        for points in ([(0, 0), (4, 4), (0, 4), (3, 0)],  # crossing, nonzero signed area
                       [(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)],  # non-adjacent touch
                       [(0, 0), (4, 0), (2, 0), (2, 2)],  # adjacent overlap
                       [(0, 0), (2, 0), (4, 0)], [(0, 0), (1, 1)],
                       [(0, 0), (np.inf, 1), (1, 0)], [(0, 0), (1, np.nan), (1, 0)],
                       [[0, 1, 2]] * 3, None):
            with self.subTest(points=points), self.assertRaises(ValueError):
                normalize_contour(points)
        t = np.arange(MAX_POINTS + 1) * (math.tau / (MAX_POINTS + 1))
        with self.assertRaises(ValueError):
            normalize_contour(np.column_stack([np.cos(t), np.sin(t)]))

    def test_utf8_point_lists_and_round_trip(self):
        p = self.root / '轮廓.csv'
        p.write_text('U (mm),V (mm)\n# 自动闭合\n-3,-2\n3,-2\n3,2\n0,1\n-3,2\n',
                     encoding='utf-8-sig')
        points = read_contour(p)
        self.assertEqual(area(points), 21.)
        dest = self.root / '另存.csv'
        self.assertEqual(write_contour(dest, points * math.pi), dest)
        np.testing.assert_array_equal(read_contour(dest), points * math.pi)
        plain = self.root / '轮廓.txt'
        plain.write_text('0 0\n1\t0\n1;1\n', encoding='utf-8')
        self.assertEqual(area(read_contour(plain)), .5)
        for invalid in ('V,U\n0,0\n1,0\n1,1', '0,0\n1,0\n1,1,3', '0,0\n\n1,0'):
            p.write_text(invalid, encoding='utf-8')
            with self.assertRaises(ValueError):
                read_contour(p)

    def test_closed_polyline_with_bulges_and_unit_conversion(self):
        # Two semicircular arcs including the last-to-first segment.
        for bulge in (1, -1):
            lwp = [(0, 'LWPOLYLINE'), (90, 2), (70, 129), (10, 0), (20, 0), (42, bulge),
                   (10, 2), (20, 0), (42, bulge)]
            old = [(0, 'POLYLINE'), (66, 1), (70, 1), (0, 'VERTEX'), (10, 0), (20, 0),
                   (42, bulge), (0, 'VERTEX'), (10, 2), (20, 0), (42, bulge), (0, 'SEQEND')]
            for entity in (lwp, old):
                q = self.dxf(entity, units=5)
                np.testing.assert_allclose(np.linalg.norm(q - [10., 0.], axis=1), 10.)
                self.assertAlmostEqual(area(q), math.pi * 100., delta=.2)

    def test_dxf_circle_and_unordered_segments(self):
        p = self.dxf([(0, 'CIRCLE'), (10, 2), (20, 1), (40, .5)], units=1)
        np.testing.assert_allclose(np.linalg.norm(p - [50.8, 25.4], axis=1), 12.7)
        p = self.dxf(line(0, 1, 2, 1), line(2, 0, 0, 0), line(2, 0, 2, 1), line(0, 0, 0, 1))
        self.assertEqual(area(p), 2.)
        p = self.dxf(line(0, -1, 0, 1), [(0, 'ARC'), (10, 0), (20, 0), (40, 1), (50, 270), (51, 90)])
        self.assertAlmostEqual(area(p), math.pi/2, delta=.001)
        self.assertAlmostEqual(p[:, 0].min(), 0.)

    def test_reject_bad_dxf_and_multiple_loops(self):
        circle = [(0, 'CIRCLE'), (10, 0), (20, 1), (40, 1)]
        tri = [line(0, 0, 1, 0), line(1, 0, 0, 1), line(0, 1, 0, 0)]
        for entities in ([circle, circle], [circle, [(0, 'TEXT')]], [circle, *tri],
                         tri + tri, tri[:-1], [circle + [(210, 1.)]],
                         [line(0, 0, 1, 0) + [(31, 0.5)], *tri[1:]],
                         [[(0, 'LWPOLYLINE'), (70, 0), (90, 3), (10, 0), (20, 0),
                           (10, 1), (20, 0), (10, 0), (20, 1)]],
                         [[(0, 'POLYLINE'), (70, 1), (0, 'VERTEX'), (10, 0), (20, 1)]]):
            with self.subTest(entities=entities), self.assertRaises(ValueError):
                self.dxf(*entities)
        with self.assertRaises(ValueError):
            self.dxf(circle, units=90)
