"""Independent transport physics checks for finite pupils, coatings and multiple LEDs.

The geometric benchmarks use closed, outward-oriented boxes with nonconsecutive
CAD face IDs. The directed-beam tests load a single physical ray from a table,
so neither the chip diagram nor a large cosine exponent enters the reference.
"""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
import os

import numpy as np

from assembly import material, simulate
from camera_model import projected_angle
from surface_tools import mesh_tag, triangles_for


def _box(name, lo, hi):
    a, b = np.asarray(lo, float), np.asarray(hi, float)
    cube = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                     [0,0,1], [1,0,1], [1,1,1], [0,1,1]])
    vertices = a + (b-a)*cube
    quads = np.array([[0,3,2,1], [4,5,6,7], [0,1,5,4],
                      [1,2,6,5], [2,3,7,6], [3,0,4,7]])
    mesh = vertices[quads[:, [0,1,2,0,2,3]]].reshape(-1,3,3).astype(np.float32)
    return dict(name=name, mesh=mesh, volume=float(np.prod(b-a)), bbox=np.array([a,b]),
                face_ids=np.repeat([4, 7, 9, 12, 13, 18], 2).astype(np.int32))


def _disk_integral(distance, radius, offset):
    """Integrate cos(theta) dOmega over a shifted circular pupil in polar coordinates."""
    x, weights = np.polynomial.legendre.leggauss(48)
    r = radius * (x[:, None]+1.)/2.
    phi = math.pi * (x[None, :]+1.)
    r2 = distance**2 + r**2 + offset**2 - 2.*offset*r*np.cos(phi)
    return float((distance**2 * r/r2**2 * weights[:, None] * weights[None, :]).sum()
                 * radius/2. * math.pi)


def _coating(selector, rho, **kwargs):
    return dict(dict(selector=selector, mode='coat', rho=rho, specular=1.), **kwargs)


class OpticalUpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        for side, sign in [('up', 1), ('down', -1)]:
            file = Path(cls.dir.name) / (side + '.csv')
            file.write_text(f'x,y,z,dx,dy,dz,weight\n0,0,0,0,0,{sign},1\n', encoding='utf-8')
            setattr(cls, side, dict(source_mode='rays', ray_csv=str(file), ray_flux_lm=1.0))

    def run_case(self, *objects, **changes):
        cfg = dict(source=[.2,.1,0.], axis='+Z', detector=[0.,0.,10.],
                   mcd=[100,0,0], led_size=0., rotation=0., exponent=1.,
                   width=20., roi=8., pixels=41, angle=30., roi_mode='circle',
                   max_bounces=24, seed=101, rays=4096, materials=[m for _,m in objects])
        cfg.update(changes)
        forced=os.getenv('RAYLAB_TEST_ASSEMBLY_BACKEND')
        if forced:
            cfg['backend']=forced
        out = simulate(cfg, parts=[part for part,_ in objects])
        self.assertIn(out['compute_backend'],('optix','cuda','metal','cpu'))
        if forced:
            self.assertEqual(out['compute_backend'],forced)
        self.assertAlmostEqual(sum(out[k] for k in ('absorbed', 'escaped', 'truncated', 'captured')),
                               out['emitted'], delta=1e-10)
        self.assertAlmostEqual(out['part_absorbed'].sum(), out['absorbed'], delta=1e-10)
        area = (cfg['width']*.001/cfg['pixels'])**2
        self.assertAlmostEqual(out['grid'].sum()*area, out['captured'], delta=1e-10)
        self.assertAlmostEqual((out['luminance']*projected_angle(cfg)).sum()*area,
                               out['cone_flux'], delta=1e-10)
        return out

    def probability(self, observed, expected, n):
        self.assertAlmostEqual(observed, expected,
                               delta=5.*math.sqrt(expected*(1.-expected)/n)+2./n)

    def test_finite_pupil_projected_solid_angle(self):
        cfg = dict(width=20., pixels=21, camera=dict(enabled=True, distance=20., diameter=12.,
                                                    focal=5., u=0., v=0.))
        # Parallel central disk. Integral = pi * sin(atan(a/d))^2.
        self.assertAlmostEqual(projected_angle(cfg)[10,10], math.pi*36./436., places=13)
        for d, a, u, v in [(20.,6.,-3.,4.), (10.,13.,2.,3.), (10_000.,.08,560.,-99.)]:
            cfg['camera'].update(distance=d, diameter=2.*a, u=u, v=v)
            actual = projected_angle(cfg)
            for i,j in [(10,10), (2,17), (19,12)]:
                offset = math.hypot((j-10)*20./21-u, (i-10)*20./21-v)
                numerical = _disk_integral(d, a, offset)
                self.assertAlmostEqual(actual[i,j] / numerical, 1., delta=2e-10)

    def test_off_axis_camera_acceptance_conserves_receiver(self):
        obj = (_box('unused', (2,2,2), (3,3,3)), material('unused', 'ignore'))
        n = 200_000
        common = dict(source=[0.,0.,0.], rays=n, angle=1.)
        ref = self.run_case(obj, **common)
        for u,v in [(0., 0.), (7., -5.), (-7., 5.)]:
            camera = dict(enabled=True, distance=20., diameter=18., focal=8., u=u, v=v)
            out = self.run_case(obj, camera=camera, **common)
            # The entire cone through this pupil intersects the finite square.
            # Integrate about the source 30 mm away, not the detector 20 mm away.
            expected = _disk_integral(30., 9., math.hypot(u,v))/math.pi
            self.probability(out['cone_flux']/out['emitted'], expected, n)
            np.testing.assert_array_equal(out['grid'], ref['grid'])
            np.testing.assert_array_equal(out['channel_budget'], ref['channel_budget'])
            self.assertGreater(out['cone_flux'], ref['cone_flux'])
            if u:
                weights = out['luminance'] * projected_angle(dict(camera=camera, pixels=41, width=20.))
                pos = (np.arange(41)-20)*20./41
                x = float((weights * pos).sum()/weights.sum())
                y = float((weights * pos[:,None]).sum()/weights.sum())
                self.assertGreater(math.copysign(1.,u)*x, 1.5)
                self.assertGreater(math.copysign(1.,v)*y, 1.0)

    def test_cad_plane_and_triangle_precedence(self):
        mirror = _box('mirror', (-4,-4,-2), (4,4,-1))
        tag = mesh_tag(mirror)
        cad = dict(type='cad', id=7, tag=tag)
        plane = dict(type='plane', seed=3, tag=tag)
        for query in [cad, plane, dict(type='smooth', seed=2, angle=2.)]:
            np.testing.assert_array_equal(triangles_for(mirror, query), [2,3])
        ignored = (_box('inactive', (-4,-4,-.9), (4,4,-.1)), material('inactive', 'ignore'))
        other = (_box('other', (8,8,-2), (9,9,-1)),
                 dict(material('other'), surfaces=[_coating(dict(type='cad', id=7), .1)]))
        for query in [cad, plane]:
            rules = [_coating(dict(type='all'), .5), _coating(query, .7),
                     _coating(dict(type='triangle', seed=2), .2)]
            model = dict(material('mirror'), surfaces=rules)
            # Both rays hit the same CAD face, on opposite sides of its diagonal.
            for x,y,expected in [(.2,.1,.2), (.1,.2,.7)]:
                out = self.run_case(ignored, other, (mirror, model), source=[x,y,0.], **self.down)
                self.assertAlmostEqual(out['captured'], expected, places=11)
                np.testing.assert_allclose(out['part_absorbed'], [0,0,1.-expected], atol=1e-11)
        broken = deepcopy(mirror)
        broken['mesh'][0,0,2] -= .2
        with self.assertRaises(ValueError):
            triangles_for(broken, cad)

    def test_rough_mirror_normal_incidence(self):
        mirror = _box('mirror', (-4,-4,-2), (4,4,-1))
        n = 160_000
        smooth = dict(material('mirror', rho=1.), specular=1.)
        base = self.run_case((mirror, smooth), angle=20., **self.down)
        self.assertAlmostEqual(base['cone_flux'], 1., places=12)
        # At normal incidence the reflected polar angle is twice the normal
        # perturbation. The RMS tilt is 10 deg, so P(theta <= 20) = 1-exp(-1).
        rough = dict(smooth, roughness=10.)
        out = self.run_case((mirror, rough), angle=20., rays=n, **self.down)
        self.probability(out['cone_flux'], 1.-math.exp(-1.), n)
        self.assertGreater(out['escaped'], 0.)
        self.assertEqual(out['absorbed'], 0.)

    def test_tabulated_intensity_is_per_steradian(self):
        mirror = _box('mirror', (-4,-4,-2), (4,4,-1))
        n = 160_000
        base = dict(material('mirror', rho=1.), specular=0.)
        lambert = self.run_case((mirror, base), rays=n, **self.down)
        self.probability(lambert['cone_flux'], .25, n)
        # The tabulated constant intensity integrates to 1-cos(30 deg) of the
        # hemisphere, unlike a uniform theta sampler or Lambertian scattering.
        curve = [[0., 3.], [90., 3.]]
        for rule in [dict(base, curve=curve),
                     dict(base, curve=[[0,1],[10,1]], surfaces=[
                         _coating(dict(type='cad', id=7), 1., specular=0., curve=curve)])]:
            out = self.run_case((mirror, rule), rays=n, **self.down)
            self.probability(out['cone_flux'], 1.-math.sqrt(.75), n)
            self.assertAlmostEqual(out['captured'], out['reflected_flux'], delta=1e-11)

    def test_coating_hit_from_inside_retains_bulk_medium(self):
        plate = _box('window', (-4,-4,1), (4,4,3))
        glass = dict(material('window', 'glass'), ior=1., mu_s=0., mu_a=.1)
        bare = self.run_case((plate, glass), **self.up)
        self.assertAlmostEqual(bare['captured'], math.exp(-.2), delta=1e-11)
        for rho in (.75, 0.):
            surfaces = [_coating(dict(type='cad', id=7), rho)]
            out = self.run_case((plate, dict(glass, surfaces=surfaces)), **self.up)
            # Two 2-mm traversals in the same material. A mistaken medium switch
            # at the coating would lose the return-path Beer attenuation.
            expected = rho*math.exp(-.4)
            self.assertAlmostEqual(out['escaped'], expected, delta=1e-11)
            self.assertAlmostEqual(out['absorbed'], 1.-expected, delta=1e-11)
            self.assertEqual(out['boundary_flux'] + out['truncated'] + out['captured'], 0.)

    def test_cutoff_is_unresolved_not_absorption(self):
        mirror = _box('mirror', (-4,-4,-2), (4,4,-1))
        surface = dict(material('mirror', rho=.025), specular=1.)
        for cutoff in (0., .025, .1):
            out = self.run_case((mirror, surface), cutoff=cutoff, **self.down)
            self.assertAlmostEqual(out['absorbed'], .975, delta=1e-11)
            self.assertAlmostEqual(out['truncated'], .025 if cutoff > .025 else 0., delta=1e-11)
            self.assertAlmostEqual(out['captured'], .025 if cutoff <= .025 else 0., delta=1e-11)
            self.assertEqual(out['boundary_flux'], 0.)
        plate = _box('window', (-4,-4,1), (4,4,3))
        glass = dict(material('window', 'glass'), ior=1., mu_s=0., mu_a=1.5)
        stopped = self.run_case((plate, glass), cutoff=.1, **self.up)
        self.assertAlmostEqual(stopped['truncated'], math.exp(-3.), delta=1e-11)
        self.assertAlmostEqual(stopped['absorbed'], 1.-math.exp(-3.), delta=1e-11)

    def test_two_emitters_add_independently_with_rgb_absorption(self):
        plate = _box('window', (-32,-32,1), (32,32,3))
        obj = (plate, dict(material('window', 'glass'), ior=1., mu_s=0., mu_a=.05,
                           spectral={'B': {'mu_a': .3}}))
        first = dict(source=[-2.,1.,0.], mcd=[40,0,20], rays=31_000)
        second = dict(source=[3.,-.5,0.], mcd=[110,80,70], led_size=0., exponent=2.)
        dual = self.run_case(obj, **first, extra_sources=[second])
        a = self.run_case(obj, **first, extra_sources=[dict(second, enabled=False)])
        b = self.run_case(obj, **first, enabled=False, extra_sources=[second])
        self.assertEqual(dual['total_rays'], first['rays']*5)
        for key in ('grid','rgb','luminance','channel_flux','channel_budget','part_absorbed'):
            np.testing.assert_allclose(dual[key], a[key]+b[key], rtol=2e-12, atol=1e-10)
        np.testing.assert_allclose(dual['source_budget'], np.vstack([a['source_budget'],b['source_budget']]))
        self.assertAlmostEqual(dual['emitted'], math.pi*(.060 + 2*.260/3), delta=1e-12)


if __name__ == '__main__':
    unittest.main()
