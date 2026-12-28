"""Regression checks for the software CAD preview and its picking buffers."""
import itertools
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from assembly_plot import Viewport, _raster, view_axes


class ViewportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.view = v = Viewport()
        self.addCleanup(v.close)
        v.resize(733, 401)
        mesh = np.array([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]], dtype=np.float32)
        cfg = dict(cache='part.npz', axis='+Z', width=2., detector=[0, 0, 1],
                   materials=[dict(kind='opaque', name='test')])
        self.parts = [dict(mesh=mesh, bbox=[[-1, -1, 0], [1, 1, 0]])]
        v.model(cfg, self.parts)
        v.clip_axis = -1
        v.orient('front')

    def draw(self):
        frame = G.QImage(self.view.size(), G.QImage.Format_RGB32)
        painter = G.QPainter(frame)
        try:
            self.view._draw(painter)
        finally:
            painter.end()
        return frame

    def zoom(self, x=366, y=200):
        pos = C.QPointF(x, y)
        self.view.wheelEvent(G.QWheelEvent(pos, pos, C.QPoint(), C.QPoint(0, 120),
                                         C.Qt.NoButton, C.Qt.NoModifier, C.Qt.ScrollUpdate, False))

    def camera(self):
        v = self.view
        return v._camera(view_axes(v.azimuth, v.elevation), v._receiver())

    def test_plain_light_canvas_in_front_and_isometric_views(self):
        v = self.view
        v.plane_visible = False
        for direction in ('front', 'iso'):
            v.orient(direction)
            frame = self.draw()
            # A strip beside the model, clear of navigation controls.
            strip = frame.copy(10, 40, 130, 240)
            self.assertGreater(strip.pixelColor(0, 0).lightness(), 230)
            pixels = np.frombuffer(strip.constBits().asstring(strip.byteCount()), np.uint32)
            self.assertTrue(np.all(pixels == pixels[0]))

    def test_outlines_distinguish_cad_faces_but_not_triangle_seams(self):
        v = self.view
        points = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]], np.float32)
        part = dict(self.parts[0], mesh=points[[[0,1,2], [2,3,0]]])
        v.model(v.cfg, [part])
        v.orient('front')
        v._render_mesh()
        plain, hits = v._buffer.copy(), v.tri_hit.copy()
        for ids in ([5, 5], [5, 6]):
            v.model(v.cfg, [dict(part, face_ids=np.array(ids))])
            v.orient('front')
            v._render_mesh()
            np.testing.assert_array_equal(v.tri_hit, hits)
            self.assertEqual(np.any(v._buffer != plain), ids[0] != ids[1])

    def test_grazing_angles_do_not_outline_the_diagonal_of_a_flat_face(self):
        v = self.view
        points = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]], np.float32)
        for ids in (None, [5, 5]):
            part = dict(self.parts[0], mesh=points[[[0,1,2], [2,3,0]]], face_ids=ids)
            v.model(v.cfg, [part])
            v.orient('front')
            self.camera()
            for azimuth, elevation in [(85., 0.), (-83., 7.), (0., 86.), (0., -82.)]:
                v.azimuth, v.elevation = azimuth, elevation
                v._render_mesh()
                # The middle of the face straddles both triangles, far from
                # its true boundary, even when nearly edge-on.
                y, x = np.rint(self.camera()[1][::-1]*v.ss).astype(int)
                area = np.s_[y-10:y+11, x-10:x+11]
                np.testing.assert_array_equal(np.unique(v.tri_hit[area]), [0, 1])
                self.assertTrue(np.all(v._buffer[area] == v._buffer[y, x]))

    def test_coincident_parts_keep_a_single_depth_winner(self):
        v = self.view
        v.model(dict(v.cfg, materials=v.cfg['materials']*2), self.parts*2)
        v.orient('iso')
        v._render_mesh()
        self.assertGreater(np.count_nonzero(v.hit == 0), 1000)
        self.assertFalse((v.hit == 1).any())

    def test_cut_exactly_on_a_face_keeps_every_pixel(self):
        v = self.view
        mesh = self.parts[0]['mesh'].copy()
        mesh[:, :, 2] = 26.75
        part = dict(mesh=mesh, bbox=[[-1, -1, 26.75], [1, 1, 26.75]])
        v.model(v.cfg, [part])
        v.orient('iso')
        v._render_mesh()
        expected = v.tri_hit.copy()
        self.assertTrue((expected == 0).any())
        v.clip_axis, v.clip_fraction = 2, 0.
        v._render_mesh()
        np.testing.assert_array_equal(v.tri_hit, expected)

    def test_orbit_preserves_screen_scale_and_pivot_even_after_zoom(self):
        v = self.view
        v.cfg.update(detector=[3, 1, 6], source=[-2, -1, 0])
        initial_scale, initial_pivot = self.camera()
        v.pan += [55., -20.]
        cursor = np.array([210, 235])
        self.zoom(*cursor)
        scale, pivot = self.camera()
        self.assertAlmostEqual(scale, initial_scale*1.15)
        np.testing.assert_allclose((cursor-pivot)/scale,
                                   (cursor-initial_pivot-[55., -20.])/initial_scale)
        start, end = C.QPointF(250, 240), C.QPointF(430, 70)
        v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, start, C.Qt.LeftButton,
                                       C.Qt.LeftButton, C.Qt.NoModifier))
        v.mouseMoveEvent(G.QMouseEvent(C.QEvent.MouseMove, end, C.Qt.NoButton,
                                      C.Qt.LeftButton, C.Qt.NoModifier))
        self.assertNotEqual(v.azimuth, 0.)
        _, _, actual, centre, _, _ = v._render_mesh(preview=True)
        self.assertEqual(actual, scale)
        np.testing.assert_array_equal(centre, pivot)
        v.mouseReleaseEvent(G.QMouseEvent(C.QEvent.MouseButtonRelease, end, C.Qt.LeftButton,
                                         C.Qt.NoButton, C.Qt.NoModifier))
        for direction in (None, 'right', 'back', 'top', 'bottom', 'iso', 'front'):
            if direction:
                v.orient(direction)
            actual, centre = self.camera()
            self.assertEqual(actual, scale)
            np.testing.assert_array_equal(centre, pivot)

    def test_fit_uses_current_direction_and_home_resets(self):
        v = self.view
        original, _ = self.camera()
        v.cfg['source'] = [1, 2, 40]
        v.clip_axis, v.clip_fraction = 1, .3
        v.orient('right')
        self.assertEqual(self.camera()[0], original)
        self.zoom()
        v.pan += [120., 80.]
        v.orient('fit')
        self.assertEqual((v.azimuth, v.elevation, v.zoom), (90., 0., 1.))
        np.testing.assert_array_equal(v.pan, [0., 0.])
        scale, pivot = self.camera()
        self.assertLess(scale, original)
        limits = np.vstack((v._corners, v._receiver(), v.cfg['source']))
        screen = (limits-v.origin) @ view_axes(90., 0.)[:2].T * [scale, -scale] + pivot
        self.assertTrue(((screen >= 0) & (screen < [v.width(), v.height()])).all())
        self.zoom()
        self.draw()
        home = next(poly.boundingRect().center() for key, poly in v._nav if key == 'home')
        v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, home, C.Qt.LeftButton,
                                       C.Qt.LeftButton, C.Qt.NoModifier))
        v.mouseReleaseEvent(G.QMouseEvent(C.QEvent.MouseButtonRelease, home, C.Qt.LeftButton,
                                         C.Qt.NoButton, C.Qt.NoModifier))
        self.assertEqual((v.azimuth, v.elevation, v.zoom), (30., 26., 1.))
        self.assertFalse(v._refine.isActive())
        np.testing.assert_array_equal(v.pan, [0., 0.])

    def test_result_refresh_keeps_camera_but_new_model_fits(self):
        v = self.view
        self.camera()
        self.zoom(170, 130)
        v.orient('top')
        v.visible[0] = False
        scale, pivot = self.camera()
        result = dict(paths=[], path_rgb=[])
        v.model(dict(v.cfg, width=50.), self.parts, result)
        actual, centre = self.camera()
        self.assertEqual(actual, scale)
        np.testing.assert_array_equal(centre, pivot)
        self.assertFalse(v.visible[0])
        self.assertEqual(v.elevation, 90.)
        v.model(dict(v.cfg, cache='other.npz'), self.parts)
        self.assertTrue(v.visible[0])
        self.assertEqual(v.zoom, 1.)
        self.assertLess(self.camera()[0], scale)

    def test_wheel_refines_and_click_uses_precise_face(self):
        v = self.view
        v.resize(1100, 700)
        self.zoom(550, 350)
        self.draw()
        self.assertTrue(1 <= v.ss < 2)
        loop = C.QEventLoop()
        v._refine.timeout.connect(loop.quit)
        C.QTimer.singleShot(1000, loop.quit)
        loop.exec_()
        self.assertFalse(v._refine.isActive())
        self.draw()
        self.assertEqual(v.hit.shape, (1400, 2200))
        picked = []
        v.facePicked.connect(lambda part, tri: picked.append((part, tri)))
        self.zoom(550, 350)
        self.draw()
        self.assertTrue(1 <= v.ss < 2)
        # A further wheel event can be queued immediately before the click.
        self.zoom(550, 350)
        pos = C.QPointF(550, 350)
        v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, pos, C.Qt.LeftButton,
                                       C.Qt.LeftButton, C.Qt.ShiftModifier))
        v.mouseReleaseEvent(G.QMouseEvent(C.QEvent.MouseButtonRelease, pos, C.Qt.LeftButton,
                                         C.Qt.NoButton, C.Qt.ShiftModifier))
        self.assertEqual(picked, [(0, 0)])
        self.assertEqual(v.ss, 2)
        self.assertFalse(v._refine.isActive())

    def test_context_click_is_distinct_from_pan_receiver_and_material_selection(self):
        v = self.view
        receiver, surface, menus = [], [], []
        v.contextRequested.connect(lambda i, tri, at: menus.append((i, tri, at, v.press, v.last)))
        v.receiverPicked.connect(lambda i, tri: receiver.append((i, tri)))
        v.facePicked.connect(lambda i, tri: surface.append((i, tri)))
        pos = C.QPointF(366, 200)
        screen = C.QPointF(502, 318)

        def click(button, modifiers=C.Qt.NoModifier, pan=False):
            v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, pos, screen, button, button, modifiers))
            if pan:
                # A pan that ends where it started must not open a menu.
                for point in [pos+C.QPointF(20, 10), pos]:
                    v.mouseMoveEvent(G.QMouseEvent(C.QEvent.MouseMove, point, C.Qt.NoButton,
                                                  button, modifiers))
            v.mouseReleaseEvent(G.QMouseEvent(C.QEvent.MouseButtonRelease, pos, screen, button,
                                             C.Qt.NoButton, modifiers))

        click(C.Qt.RightButton, pan=True)
        self.assertFalse(receiver)
        self.assertFalse(menus)
        self.zoom()
        self.draw()
        # Small previews keep full antialiasing even during motion.
        self.assertEqual(v.hit.shape, (802, 1466))
        click(C.Qt.RightButton)
        self.assertEqual(v.ss, 2)
        self.assertFalse(v._refine.isActive())
        self.assertEqual(menus, [(0, 0, screen.toPoint(), None, None)])
        v.set_receiver_mode(True)
        click(C.Qt.LeftButton)
        v.set_receiver_mode(False)
        click(C.Qt.LeftButton, C.Qt.ShiftModifier)
        v.face_mode = True
        click(C.Qt.RightButton)
        self.assertEqual(receiver, [(0, 0)])
        self.assertEqual(surface, [(0, 0)])
        self.assertEqual(len(menus), 1)
        v.face_mode = False
        pos = C.QPointF(8, 8)
        click(C.Qt.RightButton)
        self.assertEqual(menus[-1][:2], (-1, -1))

    def test_control_click_stays_secondary_when_control_released_on_mac(self):
        v = self.view
        menus = []
        v.contextRequested.connect(lambda i, tri, at: menus.append((i, tri)))
        pos = C.QPointF(366, 200)
        end = pos+C.QPointF(20, 10)
        with patch('assembly_plot.MACOS', True):
            for point in (pos, end):
                v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, pos, C.Qt.LeftButton,
                                               C.Qt.LeftButton, C.Qt.MetaModifier))
                if point != pos:
                    v.mouseMoveEvent(G.QMouseEvent(C.QEvent.MouseMove, point, C.Qt.NoButton,
                                                  C.Qt.LeftButton, C.Qt.NoModifier))
                v.mouseReleaseEvent(G.QMouseEvent(C.QEvent.MouseButtonRelease, point, C.Qt.LeftButton,
                                                 C.Qt.NoButton, C.Qt.NoModifier))
        self.assertEqual(menus, [(0, 0)])
        np.testing.assert_array_equal(v.pan, [20., 10.])
        self.assertEqual(v.azimuth, 0.)

    def test_rotate_and_pan_refine_on_release(self):
        v = self.view
        v.resize(1401, 801)
        self.enterContext(patch.object(v, 'devicePixelRatioF', return_value=2.))
        for button in (C.Qt.LeftButton, C.Qt.RightButton):
            start, end = C.QPointF(400, 300), C.QPointF(520, 320)
            v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, start, button,
                                           button, C.Qt.NoModifier))
            v.mouseMoveEvent(G.QMouseEvent(C.QEvent.MouseMove, end, C.Qt.NoButton,
                                          button, C.Qt.NoModifier))
            self.draw()
            self.assertTrue(v._refine.isActive())
            self.assertGreater(v.hit.shape[0], v.height())
            self.assertGreater(v.hit.shape[1], v.width())
            self.assertLess(v.ss, 2)
            v.mouseReleaseEvent(G.QMouseEvent(C.QEvent.MouseButtonRelease, end, button,
                                             C.Qt.NoButton, C.Qt.NoModifier))
            self.draw()
            self.assertFalse(v._refine.isActive())
            self.assertEqual(v.hit.shape, (1602, 2802))
        self.assertNotEqual(v.azimuth, 0.)
        np.testing.assert_array_equal(v.pan, [120., 20.])

    def test_paused_orbit_refines_and_fractional_scale_picks_correctly(self):
        v = self.view
        v.resize(1601, 901)
        start, end = C.QPointF(700, 400), C.QPointF(730, 410)
        v.mousePressEvent(G.QMouseEvent(C.QEvent.MouseButtonPress, start, C.Qt.LeftButton,
                                       C.Qt.LeftButton, C.Qt.NoModifier))
        v.mouseMoveEvent(G.QMouseEvent(C.QEvent.MouseMove, end, C.Qt.NoButton,
                                      C.Qt.LeftButton, C.Qt.NoModifier))
        self.draw()
        self.assertGreaterEqual(v.ss, 1)
        preview_scale = v.ss
        loop = C.QEventLoop()
        v._refine.timeout.connect(loop.quit)
        C.QTimer.singleShot(1000, loop.quit)
        loop.exec_()
        self.draw()
        self.assertGreater(v.ss, preview_scale)
        self.assertLess(v.ss, 2)
        self.assertEqual(v._pick_at(C.QPoint(800, 450)), (0, 0))
        self.assertEqual(v._pick_at(C.QPoint(-1, 450)), (-1, -1))
        self.assertEqual(v._pixel_at(C.QPoint(v.width(), 450)), (-1, -1))

    def test_scanline_bounds_preserve_triangle_coverage(self):
        # Include flat edges, almost edge-on facets, both winding orders and
        # triangles with corners beyond the viewport.
        y, x = np.indices((70, 100))
        for corners in [((-8, 2), (85, 2), (56, 58)), ((0, 62), (92, 62), (30, 7)),
                        ((-20, -6), (125, 66), (55, 32)), ((3, 36), (92, 36), (77, 36.01))]:
            for order in itertools.permutations(corners):
                points = np.array(order, dtype=np.float32)
                a, b, c = points.astype(float)
                ux, uy = b - a
                vx, vy = c - a
                det = ux*vy - vx*uy
                u = ((x-a[0])*vy - (y-a[1])*vx) / det
                v = ((y-a[1])*ux - (x-a[0])*uy) / det
                inside = (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1.0000001)
                mesh = np.zeros((1, 3, 3), np.float32)
                mesh[0, :, :2] = points * [1, -1]
                _, parts, faces, _ = _raster(mesh, np.zeros(1, np.int32), np.eye(3), np.zeros(3),
                                          np.zeros((1, 3), np.uint8), np.ones(1, bool), 0, -1,
                                          0., 1., 70, 100, 0., 0., np.zeros(1, bool))
                np.testing.assert_array_equal(parts == 0, inside)
                np.testing.assert_array_equal(faces == 0, inside)
