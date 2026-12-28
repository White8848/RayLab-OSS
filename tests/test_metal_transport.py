"""Compare the Metal transport with the double-precision CPU on generated geometry."""

import ctypes as C
import math
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from assembly import default_project, material, simulate

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class _TransportCases:
    def beam(self, direction=1):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        csv = Path(directory.name) / 'beam.csv'
        csv.write_text(f'x,y,z,dx,dy,dz,weight\n0,0,0,0,0,{direction},1\n', encoding='utf8')
        return dict(source_mode='rays', ray_csv=str(csv), ray_flux_lm=1.)

    def compare(self, parts, materials, **changes):
        cfg = default_project()
        cfg.update(source=[.125, .0625, 0.], detector=[0., 0., 10.], axis='+Z',
                   width=20., roi=8., pixels=31, angle=35., rays=4099, seed=0xCAFE1234,
                   max_bounces=64, materials=materials, mcd=[100, 0, 0], strict_backend=True)
        cfg.update(changes)
        cpu = simulate(dict(cfg, backend='cpu', cpu_threads=2), parts=parts)
        gpu = simulate(dict(cfg, backend='metal'), parts=parts)
        self.assertEqual(cpu['compute_backend'], 'cpu')
        self.assertEqual(gpu['compute_backend'], 'metal')
        area = (.001 * cfg['width'] / cfg['pixels']) ** 2
        np.testing.assert_allclose(gpu['channel_budget'].sum(axis=1), gpu['channel_flux'],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(gpu['rgb'].sum(axis=(1, 2)) * area,
                                   gpu['channel_budget'][:, 0], rtol=0, atol=1e-10)
        self.assertAlmostEqual(gpu['part_absorbed'].sum(), gpu['absorbed'], delta=1e-10)
        self.assertEqual(gpu['total_rays'], cpu['total_rays'])
        np.testing.assert_array_equal(gpu['path_rgb'], cpu['path_rgb'])
        return cpu, gpu

    def test_single_pixel_and_striped_counter_carries(self):
        # Exceed 256 unit contributions even in each of the 4096 total counters.
        # The odd launch size exercises the final partial batch.
        ignored = _box('unused', (-1, -1, 1), (1, 1, 2))
        cpu, gpu = self.compare([ignored], [material('unused', 'ignore')],
                                rays=4096 * 256 + 17, **self.beam())
        np.testing.assert_array_equal(gpu['grid'], cpu['grid'])
        self.assertEqual(np.count_nonzero(gpu['grid']), 1)
        self.assertAlmostEqual(gpu['cone_flux'], 1.)
        np.testing.assert_allclose(gpu['paths'], cpu['paths'], atol=1e-6, equal_nan=True)

    def test_reuse_after_changing_material_and_grid_size(self):
        mirror = _box('mirror', (-4, -4, -2), (4, 4, -1))
        beam = self.beam(-1)
        # Change reflectivity without resizing, exceed the 1 MiB grid cache
        # limit, then return to a smaller image with fresh counters.
        for pixels, rho in [(31, .75), (31, .25), (259, .5), (17, 0.), (31, .75)]:
            with self.subTest(pixels=pixels, rho=rho):
                model = dict(material('mirror', rho=rho), specular=1.)
                cpu, gpu = self.compare([mirror], [model], pixels=pixels, **beam)
                self.assertAlmostEqual(gpu['captured'], rho)
                for key in ('grid', 'channel_budget', 'part_absorbed', 'paths'):
                    np.testing.assert_array_equal(gpu[key], cpu[key], err_msg=key)

    def test_face_coating_and_absorption(self):
        mirror = _box('mirror', (-4, -4, -2), (4, 4, -1))
        coat = dict(selector=dict(type='cad', id=7), mode='coat', rho=.73, specular=1.)
        model = dict(material('mirror', rho=0.), surfaces=[coat])
        watch = dict(part=0, id=7, name='coating')
        cpu, gpu = self.compare([mirror], [model], watch_faces=[watch], rays=131_099,
                                **self.beam(-1))
        self.assertAlmostEqual(gpu['reflected_flux'], .73, delta=2e-7)
        self.assertAlmostEqual(gpu['receiver_absorbed']['coating'], .27, delta=2e-7)
        for key in ('part_surface_absorbed', 'part_reflected', 'channel_budget', 'paths'):
            np.testing.assert_allclose(gpu[key], cpu[key], atol=2e-7, equal_nan=True, err_msg=key)

    def test_bonded_rgb_windows_and_receivers(self):
        parts = [_box('a', (-3, -3, 1), (3, 3, 2)), _box('b', (-3, -3, 2), (3, 3, 4))]
        alpha = np.array([.04, .09, .27])
        a = dict(material('a', 'glass'), interface='ideal', mu_a=.12)
        b = dict(material('b', 'glass'), interface='ideal',
                 spectral={c: dict(mu_a=k) for c, k in zip('RGB', alpha)})
        cpu, gpu = self.compare(
            parts, [a, b], mcd=[100, 100, 100], contacts=[dict(a=0, b=1, mode='bonded')],
            watch_faces=[dict(part=1, id=4, name='joint')], incident_face=dict(part=0, id=7),
            extra_incident_faces=[dict(part=1, id=4), dict(part=1, id=7), dict(part=0, id=4)],
            aux_screen=dict(name='far', center=[0., 0., 15.], width=2.),
            camera=dict(enabled=True, distance=20., diameter=10., focal=8., u=.1, v=.2),
            **self.beam())
        expected = np.exp(-.12 - 2 * alpha)
        np.testing.assert_allclose(gpu['channel_budget'][:, 0], expected / 3, atol=3e-7)
        self.assertAlmostEqual(gpu['incident_flux'], math.exp(-.12), delta=3e-7)
        # Both sides of a bonded interface receive the same crossing. The
        # outer faces see the beam before and after attenuation respectively.
        np.testing.assert_allclose(gpu['incident_fluxes'],
                                   [math.exp(-.12), math.exp(-.12), expected.mean(), 1.], atol=3e-7)
        np.testing.assert_allclose(gpu['incident_grids'].sum(axis=(1, 2)) * (.020/31)**2,
                                   gpu['incident_fluxes'], rtol=1.e-8)
        self.assertAlmostEqual(gpu['receiver_flux']['joint'], math.exp(-.12), delta=3e-7)
        self.assertAlmostEqual(gpu['receiver_flux']['far'], expected.mean(), delta=3e-7)
        for key in ('part_absorbed', 'part_transmitted', 'source_budget', 'incident_grid',
                    'incident_grids', 'incident_fluxes', 'rgb_luminance', 'paths'):
            np.testing.assert_allclose(gpu[key], cpu[key], rtol=2e-6, atol=3e-7, err_msg=key)

    def test_sloped_cells_outside_screen_with_reverse_beams(self):
        from surface_receiver import cell_areas, centers_mm, layout

        # The 2 x 4 mm footprint has an actual area of 10 mm² at this slope.
        part = _box('slope', (12., -2., 1.), (14., 2., 2.))
        part['mesh'][:, :, 2] += .75 * (part['mesh'][:, :, 0] - 13.)
        face = dict(part=0, id=7)
        surface = layout(part, face, np.flatnonzero(part['face_ids'] == 7), 5)
        areas = cell_areas(surface)
        self.assertAlmostEqual(areas.sum(), 10.)
        # Give every cell a distinct flux to catch any index permutation.
        beam = self.beam(-1)
        lamps = [dict(beam, source=[x, y, 6.], mcd=[1., 0., 0.], ray_flux_lm=i+1.)
                 for i, (x, y, _) in enumerate(centers_mm(surface, part))]
        cpu, gpu = self.compare([part], [material('slope', rho=0.)],
                                pixels=5, rays=17, **lamps[0], extra_sources=lamps[1:],
                                incident_face=face, watch_faces=[dict(face, name='slope')])
        for r in (cpu, gpu):
            np.testing.assert_allclose(r['incident_grid'].ravel() * areas * 1.e-6, np.arange(1, 26))
            self.assertAlmostEqual(r['receiver_flux']['slope'], 325.)
            self.assertAlmostEqual(r['incident_metrics']['mean'], 325. / 10.e-6)

    def test_side_receivers_at_bonded_interface_on_return_pass(self):
        parts = [_box('a', (12., -2., -2.), (13., 2., 2.)),
                 _box('b', (13., -2., -2.), (14., 2., 2.)),
                 _box('mirror', (15., -2., -2.), (16., 2., 2.))]
        mats = [dict(material(name, 'glass'), interface='ideal', mu_a=0.) for name in ('a', 'b')]
        mats.append(dict(material('mirror', rho=.5), specular=1.))
        a, b = dict(part=0, id=12), dict(part=1, id=18)
        cpu, gpu = self.compare(parts, mats, contacts=[dict(a=0, b=1, mode='bonded')],
                                incident_face=a, extra_incident_faces=[b],
                                watch_faces=[dict(a, name='a'), dict(b, name='b')],
                                source=[.113, .173, .239], tilt=90., **self.beam())
        for r in (cpu, gpu):
            np.testing.assert_allclose(r['incident_fluxes'], [1.5, 1.5])
            np.testing.assert_allclose([r['receiver_flux'][k] for k in ('a', 'b')], [1.5, 1.5])
        np.testing.assert_allclose(gpu['incident_grids'], cpu['incident_grids'])

    def test_cylindrical_wall_separates_hits_with_identical_screen_projection(self):
        # Two rings of horizontal beams. Upper and lower cells at a given
        # azimuth would coincide in the XY screen projection.
        angles = np.arange(18) * (2 * np.pi / 18)
        base = np.column_stack([4 * np.cos(angles), 4 * np.sin(angles), -np.ones(18)])
        end = np.roll(base, -1, axis=0)
        quads = np.stack([base, end, end + [0, 0, 2], base + [0, 0, 2]], axis=1)
        wall = dict(name='wall', face_ids=np.full(36, 8, np.int32),
                    mesh=quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3).astype(np.float32))
        beam = self.beam()
        lamps = [dict(beam, source=[0., 0., height], tilt=90., azimuth=20.*j+10.,
                      mcd=[1., 0., 0.], ray_flux_lm=2.*j+k+1.)
                 for j in range(18) for k, height in enumerate((-.55, .65))]
        cpu, gpu = self.compare([wall], [material('wall', rho=0.)], pixels=6, rays=13,
                                **lamps[0], extra_sources=lamps[1:], incident_face=dict(part=0, id=8))
        for r in (cpu, gpu):
            areas = r['incident_surfaces'][0]['cell_mm2']
            np.testing.assert_allclose(areas, 8 * np.sin(np.pi / 18), rtol=1.e-6)
            np.testing.assert_allclose(r['incident_grid'].ravel() * areas * 1.e-6, np.arange(1, 37))

    def test_two_sources_with_angular_tables(self):
        # A collimated beam reaches the screen directly. A second lamp illuminates
        # a diffuser uniformly over 10 degrees and returns within a 20-degree cone.
        mirror = _box('reflector', (-4, -4, -2), (4, 4, -1))
        model = dict(material('reflector', rho=.8), curve=[[0., 1.], [20., 1.]])
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / 'angles.csv'
            csv.write_text('degrees,intensity\n0,1\n10,1\n', encoding='utf8')
            lamp = dict(source=[-.5, .2, 0.], led_size=0., mcd=[100, 0, 0], tilt=180.,
                        source_mode='angular', angle_csv=str(csv), angle_policy='zero',
                        angle_flux_lm=1.)
            cpu, gpu = self.compare([mirror], [model], angle=10., rays=32_771,
                                    extra_sources=[lamp], **self.beam())
        self.assertAlmostEqual(gpu['direct_flux'], 1., delta=1e-7)
        self.assertAlmostEqual(gpu['reflected_flux'], .8, delta=1e-7)
        portion = (1 - math.cos(math.radians(10))) / (1 - math.cos(math.radians(20)))
        self.assertAlmostEqual(gpu['cone_flux'], 1 + .8 * portion, delta=.012)
        self.assertAlmostEqual(gpu['cone_flux'], cpu['cone_flux'], delta=.0002)
        self.assertLess(np.abs(gpu['grid'] - cpu['grid']).sum(), .003 * cpu['grid'].sum())

    def test_scattering_with_rough_reflector(self):
        parts = [_box('wall', (4, -16, -1), (5, 16, 11)),
                 _box('diffuser', (-12, -12, 1), (3.8, 12, 3))]
        wall = dict(material('wall', rho=.87), specular=.9, roughness=4.)
        plate = dict(material('diffuser', 'glass'), ior=1.46, mu_s=.43, g=.72, mu_a=.06,
                     spectral={'B': dict(mu_a=.21)})
        cpu, gpu = self.compare(parts, [wall, plate], mcd=[100, 180, 60], rays=32_771,
                                led_size=.25, rotation=17., exponent=2.)
        for key in ('scatter_flux', 'reflected_flux', 'direct_flux', 'absorbed'):
            self.assertGreater(gpu[key], .005 * gpu['emitted'], key)
        # Float rounding can alter grazing hits, scatter branches and pixel boundaries.
        for key in ('channel_budget', 'part_absorbed', 'cone_flux', 'scatter_flux',
                    'reflected_flux', 'direct_flux'):
            np.testing.assert_allclose(gpu[key], cpu[key], rtol=0, atol=.002 * cpu['emitted'],
                                       err_msg=key)
        self.assertLess(np.abs(gpu['rgb'] - cpu['rgb']).sum(), .02 * cpu['rgb'].sum())


class MetalReferenceTests(_TransportCases, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import compute_device
        import metal_backend
        suffix = '.dylib' if sys.platform == 'darwin' else '.dll'
        file = Path(__file__).resolve().parents[1] / 'work/metal' / ('reference' + suffix)
        if not file.is_file() and not os.environ.get('RAYLAB_TEST_REQUIRE_REFERENCE'):
            raise unittest.SkipTest('Metal host reference has not been compiled')
        ref = C.CDLL(str(file)).rl_reference_v3
        ref.argtypes = [C.POINTER(C.c_void_p), C.c_uint32]
        ref.restype = None

        def dispatch(arrays, rays):
            assert len(arrays) == 16
            ref((C.c_void_p * 16)(*(a.ctypes.data for a in arrays)), rays)

        compute_device.inventory.cache_clear()
        cls.addClassCleanup(compute_device.inventory.cache_clear)
        cls.enterClassContext(patch.object(compute_device, 'MACOS', True))
        cls.enterClassContext(patch.object(metal_backend, 'probe', return_value=('Host reference', '')))
        cls.enterClassContext(patch.object(metal_backend, '_dispatch', dispatch))

    def test_known_answer_and_benchmark(self):
        import metal_backend
        metal_backend._check_device('Host reference')
        self.assertLess(metal_backend.benchmark()['max_flux_delta_over_emitted'], .001)


class ChipTests(unittest.TestCase):
    def test_m4_and_newer(self):
        from metal_backend import supported_chip
        for name in ['Apple M4', 'Apple M4 Pro', 'Apple M4 Max', 'Apple M5', 'Apple M10 Ultra']:
            self.assertTrue(supported_chip(name))
        for name in ['Apple M3 Max', 'Apple M1', 'Apple M40X', 'VirtualApple', 'Intel', '']:
            self.assertFalse(supported_chip(name))


class MetalCheckpointTests(unittest.TestCase):
    """Exercise the ctypes callback even on hosts without a Metal device."""

    @staticmethod
    def dispatch(path, pointers, sizes, count, rays, checkpoint, msg, length):
        for done in (0, 65536, rays):
            if checkpoint(done):
                return 2
        return 0

    def setUp(self):
        import metal_backend

        self.lib = SimpleNamespace(rl_metal_trace_v4=self.dispatch)
        self.enterContext(patch.object(metal_backend, '_bridge', return_value=self.lib))
        self.metal = metal_backend

    def test_cancel_before_readback(self):
        from assembly_gpu import SceneParams
        from portable_trace import TraceCancelled

        p = SceneParams(grid=1, totals=2, losses=3, paths=4)
        handles = [np.full(4, 1., dtype=np.float64) for _ in range(4)]
        done = []
        with self.assertRaises(TraceCancelled):
            self.metal.trace(p, 65539, handles, cancelled=lambda: bool(done), progress=done.append)
        self.assertEqual(done, [65536])
        for buffer in handles:
            np.testing.assert_array_equal(buffer, 1.)

    def test_progress_and_callback_failure(self):
        done = []
        self.metal._dispatch([], 65539, progress=done.append)
        self.assertEqual(done, [65536, 65539])

        def fail(completed):
            raise ValueError('progress failed')

        with self.assertRaisesRegex(ValueError, 'progress failed'):
            self.metal._dispatch([], 65539, progress=fail)

    def test_old_bridge_keeps_noninteractive_dispatch_only(self):
        del self.lib.rl_metal_trace_v4
        self.lib.rl_metal_trace_v3 = lambda *args: 0
        self.metal._dispatch([], 65539)
        with self.assertRaisesRegex(ValueError, '更新 RayLab'):
            self.metal._dispatch([], 65539, cancelled=lambda: False)


class MetalDeviceTests(_TransportCases, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import compute_device
        import metal_backend
        name, reason = metal_backend.probe()
        if not name and sys.platform == 'darwin':
            brand = compute_device.cpu_name()
            if metal_backend.supported_chip(brand):
                raise AssertionError(reason)
            if '(Virtual)' in brand and os.getenv('RAYLAB_TEST_VIRTUAL_METAL'):
                # Exercise the real pipeline on a CI virtual GPU. Only the
                # product's chip eligibility check is bypassed, in tests only.
                name = metal_backend._device_name()
                metal_backend._check_device(name)
                compute_device.inventory.cache_clear()
                cls.addClassCleanup(compute_device.inventory.cache_clear)
                cls.enterClassContext(patch.object(metal_backend, 'probe', return_value=(name, '')))
        if not name:
            raise unittest.SkipTest(reason)

    def test_interrupted_dispatch_then_replay(self):
        from portable_trace import TraceCancelled

        parts = [_box('unused', (-1, -1, 1), (1, 1, 2))]
        cfg = default_project()
        cfg.update(materials=[material('unused', 'ignore')], backend='metal', strict_backend=True,
                   rays=131_099, pixels=31, mcd=[100, 0, 0])
        reference = simulate(cfg, parts)
        completed = []

        def progress(done, total):
            self.assertEqual(total, cfg['rays'])
            completed.append(done)

        with self.assertRaises(TraceCancelled):
            simulate(cfg, parts, cancelled=lambda: bool(completed), progress=progress)
        self.assertEqual(completed, [65536])
        completed.clear()
        replay = simulate(cfg, parts, progress=progress)
        self.assertEqual(completed, [65536, 131072, cfg['rays']])
        for key in ('grid', 'channel_budget', 'paths'):
            np.testing.assert_array_equal(replay[key], reference[key], err_msg=key)

    def test_mirror_benchmark(self):
        import metal_backend
        result = metal_backend.benchmark()
        print('Metal mirror comparison', result, flush=True)
        self.assertLessEqual(result['max_flux_delta_over_emitted'], .001)
