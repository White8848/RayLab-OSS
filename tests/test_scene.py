"""场景输入、网格拓扑、STL 内容及坐标校验。运行 python -m unittest discover -s tests"""
from collections import Counter
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import scene


class SceneTests(unittest.TestCase):
    def test_defaults_and_normalization(self):
        cfg = {"mode": " FREE ", "backend": "CUDA", "source_radius": "0", "rays": "1e6",
               "height": "4.5", "max_bounces": 0, "pixels": 3, "seed": 0}
        normalized = scene.validate(cfg)
        self.assertEqual(normalized["mode"], "free")
        self.assertEqual(normalized["backend"], "cuda")
        self.assertEqual(normalized["source_radius"], 0.0)
        self.assertEqual(normalized["rays"], 1_000_000)
        self.assertIsInstance(normalized["rays"], int)
        self.assertEqual(normalized["height"], 4.5)
        self.assertEqual(cfg["rays"], "1e6")
        self.assertEqual(scene.validate({}), scene.DEFAULTS)
        self.assertIsNot(scene.validate({}), scene.DEFAULTS)
        scene.validate(dict(pixels=2048, seed=2**31 - 1, rays=100_000_000, max_bounces=64))

    def test_invalid_parameters(self):
        invalid = {
            "pixels": [2, 2049, 5.1, True], "rays": [0, 100_000_001, "5.000000000000001"],
            "max_bounces": [-1, 65, None], "seed": [-1, 2**31, "NaN"],
            "mode": ["misspelled", "stl"], "backend": ["gpu"],
            "flux": [0, np.inf, "a", False], "angle": [0, 91],
            "source_radius": [-1, np.nan], "width": [0], "height": [40, -1],
            "z0": [0, 65], "length": [0, 95, 1e-10], "r0": [0], "r1": [-1],
            "reflectivity": [-0.01, 1.01], "ior": [0.9], "absorption": [-1],
            "typo": [123],
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    scene.validate({key: value})

    def test_mesh_layout(self):
        for mode, count in (("free", 0), ("reflector", 256), ("glass", 512)):
            with self.subTest(mode=mode):
                mesh = scene.build_mesh({"mode": mode})
                self.assertEqual(mesh.shape, (count, 3, 3))
                self.assertEqual(mesh.dtype, np.float32)
                self.assertTrue(mesh.flags.c_contiguous)

    def test_reflector_open_both_ends(self):
        faces = scene.build_mesh({"r0": 2, "r1": 10, "z0": 4, "length": 15})
        z = faces[:, :, 2]
        self.assertTrue(np.all(z.min(axis=1) == 4))
        self.assertTrue(np.all(z.max(axis=1) == 19))
        radii = np.linalg.norm(faces[:, :, :2], axis=2)
        np.testing.assert_allclose(radii, np.where(z == 4, 2, 10), rtol=1e-6)

    def test_glass_watertight_outward_normals(self):
        faces = scene.build_mesh({"mode": "glass", "r0": 4, "r1": 16, "z0": 5, "length": 30})
        edges = Counter()
        for face in faces:
            a, b, c = map(tuple, face)
            edges.update(((a, b), (b, c), (c, a)))
        self.assertTrue(all(n == 1 and edges[(b, a)] == 1 for (a, b), n in edges.items()))
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        outward = faces.mean(axis=1) - [0, 0, 20]
        self.assertTrue(np.all(np.sum(normals * outward, axis=1) > 0))
        radii = np.linalg.norm(faces[:, :, :2], axis=2)
        np.testing.assert_allclose(radii[radii > 0], 4, rtol=1e-6)
        self.assertEqual(np.count_nonzero(normals[:, 2] > 0), 128)
        self.assertEqual(np.count_nonzero(normals[:, 2] < 0), 128)


class STLTests(unittest.TestCase):
    triangle = ((-2, 4, 8), (3, 4, 9), (1, 5, 10))
    degenerate = ((0, 0, 1), (1, 0, 1), (2, 0, 1))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "镜面.stl"
        self.cfg = {"mode": "stl", "stl_path": self.path}

    @staticmethod
    def binary(*faces):
        header = struct.pack("<80sI", b"solid also valid in binary", len(faces))
        return header + b"".join(struct.pack("<12fH", 0, 0, 1, *a, *b, *c, 0) for a, b, c in faces)

    @staticmethod
    def ascii(*faces):
        lines = ["solid test"]
        for face in faces:
            lines.extend(["facet normal 0 0 1", "outer loop"])
            lines.extend(f"vertex {x:e} {y:e} {z:e}" for x, y, z in face)
            lines.extend(["endloop", "endfacet"])
        lines.append("endsolid test")
        return ("\n".join(lines) + "\n").encode()

    def test_preserve_vertices_and_drop_degenerate(self):
        for encode in (self.binary, self.ascii):
            with self.subTest(encoding=encode.__name__):
                self.path.write_bytes(encode(self.degenerate, self.triangle))
                mesh = scene.build_mesh(self.cfg)
                np.testing.assert_array_equal(mesh, [self.triangle])
                self.assertTrue(mesh.flags.c_contiguous)
                self.assertEqual(mesh.dtype, np.float32)

    def test_multiple_solids(self):
        self.path.write_bytes(b"\xef\xbb\xbf" + self.ascii(self.triangle).upper() + self.ascii(self.triangle))
        self.assertEqual(scene.build_mesh(self.cfg).shape, (2, 3, 3))

    def test_invalid_stl(self):
        with self.assertRaises(ValueError):
            scene.build_mesh(self.cfg)
        invalid = [b"", b"wrong", self.binary(self.triangle)[:-1],
                   self.ascii(self.triangle).replace(b"endloop", b"bad")]
        for encode in (self.binary, self.ascii):
            invalid.extend([encode(), encode(self.degenerate)])
            for z in (0, -1, 100, 200, float("inf"), float("nan")):
                invalid.append(encode(((0, 0, z), (1, 0, 2), (0, 1, 2))))
        for idx, data in enumerate(invalid):
            self.path.write_bytes(data)
            with self.subTest(case=idx), self.assertRaises(ValueError):
                scene.build_mesh(self.cfg)

    def test_maximum_raw_face_count(self):
        self.assertEqual(scene.MAX_TRIANGLES, 1_000_000)
        with patch.object(scene, "MAX_TRIANGLES", 1):
            for encode in (self.binary, self.ascii):
                self.path.write_bytes(encode(self.triangle, self.degenerate))
                with self.subTest(encoding=encode.__name__), self.assertRaises(ValueError):
                    scene.build_mesh(self.cfg)


if __name__ == "__main__":
    unittest.main()
