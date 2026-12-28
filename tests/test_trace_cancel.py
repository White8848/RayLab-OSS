"""Stop at transport checkpoints, without changing the meaning of a completed trace."""
import ctypes as C
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

import adaptive_trace
import assembly
import assembly_gpu
import engineering_study
from portable_trace import TraceCancelled

if __package__:
    from .test_optical_upgrade import _box
else:
    from test_optical_upgrade import _box


class TraceCancelTests(unittest.TestCase):
    def setUp(self):
        self.parts = [_box('diffuser', (-5, 1, -5), (5, 2, 5))]
        self.cfg = dict(assembly.default_project(), backend='cpu', cpu_threads=3,
                        rays=16_393, pixels=31, max_bounces=32,
                        materials=[dict(assembly.material('diffuser', 'glass'), mu_s=.5)])

    def test_cpu_progress_is_cumulative_and_results_are_identical(self):
        baseline = assembly.simulate(self.cfg, self.parts)
        reports = []
        result = assembly.simulate(self.cfg, self.parts, cancelled=Event().is_set,
                                   progress=lambda done, total: reports.append((done, total)))
        total = 3 * self.cfg['rays']
        self.assertEqual(reports[-1], (total, total))
        self.assertTrue(all(limit == total for _, limit in reports))
        counts = [done for done, _ in reports]
        self.assertEqual(counts, sorted(set(counts)))
        self.assertIn(self.cfg['rays'], counts)
        self.assertLess(counts[0], self.cfg['rays'])
        for key in ('grid', 'luminance', 'source_budget', 'paths', 'part_absorbed'):
            np.testing.assert_array_equal(result[key], baseline[key], err_msg=key)

    def test_cpu_stop_inside_first_channel_and_rerun(self):
        for threads in (1, 3):
            with self.subTest(threads=threads):
                stop = Event()
                reports = []

                def cancel(done, total):
                    reports.append(done)
                    stop.set()

                cfg = dict(self.cfg, cpu_threads=threads)
                with self.assertRaises(TraceCancelled):
                    assembly.simulate(cfg, self.parts, cancelled=stop.is_set, progress=cancel)
                self.assertEqual(len(reports), 1)
                self.assertLess(reports[0], cfg['rays'])
                stop.clear()
                result = assembly.simulate(cfg, self.parts, cancelled=stop.is_set)
                self.assertEqual(result['total_rays'], 3 * cfg['rays'])

    def test_pre_cancel_skips_mesh_loading(self):
        with self.assertRaises(TraceCancelled):
            assembly.simulate({}, cancelled=lambda: True)

    def test_interrupted_batch_is_excluded_from_adaptive_pool_and_replications(self):
        cfg = dict(self.cfg, auto_mode='adaptive', auto_batch=3000, auto_max=6, auto_min=6)
        complete = assembly.simulate(dict(cfg, rays=3000), self.parts)
        for seeds in (None, (11, 22, 33)):
            rows = []
            with patch('assembly.simulate', side_effect=[complete, TraceCancelled]) as solve:
                stop = Event()
                result = adaptive_trace.solve(cfg, parts=self.parts, seeds=seeds,
                                              cancelled=stop.is_set, on_row=rows.append)
                self.assertEqual(solve.call_args.kwargs['cancelled'], stop.is_set)
            self.assertEqual(len(rows), 1)
            if seeds:
                self.assertIsNone(result)
            else:
                self.assertEqual(result['convergence']['status'], 'cancelled')
                self.assertEqual(result['total_rays'], complete['total_rays'])
                np.testing.assert_array_equal(result['grid'], complete['grid'])
        with patch('assembly.simulate', side_effect=TraceCancelled):
            self.assertIsNone(adaptive_trace.solve(cfg, parts=self.parts))

    def test_scan_excludes_unfinished_scenario(self):
        complete = assembly.simulate(self.cfg, self.parts)
        with patch('assembly.simulate', side_effect=[complete, TraceCancelled]) as solve:
            stop = Event()
            study = engineering_study.run_scan(self.cfg, {'materials.0.mu_s': [.5, 1., 2.]},
                                               cancelled=stop.is_set)
            self.assertEqual(solve.call_args.kwargs['cancelled'], stop.is_set)
        self.assertEqual(study['status'], 'cancelled')
        self.assertEqual(len(study['rows']), 1)

    def test_cancelled_metal_does_not_restart_on_cpu(self):
        with patch('compute_device.plan', return_value=([('metal', 0), ('cpu', None)], [])), \
                patch('metal_backend.probe', return_value=('Test GPU', '')), \
                patch('metal_backend.trace', side_effect=TraceCancelled), \
                patch('portable_trace.trace') as cpu, self.assertRaises(TraceCancelled):
            assembly.simulate(self.cfg, self.parts, cancelled=Event().is_set)
        cpu.assert_not_called()

    def test_cuda_and_optix_stop_between_path_passes(self):
        for optix in (False, True):
            with self.subTest(optix=optix):
                stop = Event()
                gpu = Mock()
                gpu.bridge.rl_launch.return_value = 0

                def driver(op, *args):
                    if op == 'MemcpyDtoH_v2':
                        # A non-empty queue would normally launch another pass.
                        C.cast(args[0], C.POINTER(assembly_gpu.U))[0] = 4096
                        stop.set()

                gpu.cu.side_effect = driver
                params = assembly_gpu.OptixPass() if optix else None
                with self.assertRaises(TraceCancelled):
                    assembly_gpu._queued_trace(gpu, 1, 4096, 16, (2, 3, 4), params, cancelled=stop.is_set)
                self.assertEqual(sum(c.args[0] == 'MemcpyDtoH_v2' for c in gpu.cu.call_args_list), 1)
