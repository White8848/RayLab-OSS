"""Cancellation and close behavior for the basic RayLab window."""
import os
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import PyQt5
from PyQt5.QtTest import QTest

import cpu_reference
from engine import simulate
from portable_trace import TraceCancelled
from studio import MainWindow, Qt, W


class BasicTraceTests(unittest.TestCase):
    def test_stop_between_chunks_and_replay_identical_rays(self):
        cfg = dict(backend='cpu', mode='glass', pixels=31, rays=18_037, seed=771)
        reference = simulate(cfg)
        stop = Event()
        trace = cpu_reference._trace

        def first_chunk(*args):
            trace(*args)
            stop.set()

        with patch.object(cpu_reference, '_trace', side_effect=first_chunk) as kernel:
            with self.assertRaises(TraceCancelled):
                simulate(cfg, cancelled=stop.is_set)
            self.assertEqual(kernel.call_count, 1)
        stop.clear()
        with patch.object(cpu_reference, '_trace', wraps=trace) as kernel:
            replay = simulate(cfg, cancelled=stop.is_set)
            self.assertGreater(kernel.call_count, 1)
        for name in ('grid', 'paths', 'captured', 'absorbed', 'escaped', 'truncated'):
            np.testing.assert_array_equal(reference[name], replay[name], err_msg=name)


class BasicWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = Path(PyQt5.__file__).parent / 'Qt5' / 'plugins'
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=str(plugins)):
            cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.w = MainWindow(autorun=False)
        self.addCleanup(self.cleanup_window)
        self.errors = self.enterContext(patch.object(self.w, 'error'))
        self.w.show()
        self.w.activateWindow()
        self.app.processEvents()

    def cleanup_window(self):
        if self.w.worker:
            self.w.stop()
            self.w.worker.wait()
            self.app.processEvents()
        with patch.object(self.w, 'confirm_discard', return_value=True):
            self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def finish(self):
        self.assertTrue(self.w.worker.wait(10_000))
        self.app.processEvents()
        self.assertIsNone(self.w.worker)
        self.errors.assert_not_called()
        self.assertFalse(self.w.failed)

    def begin_trace(self):
        entered = Event()
        def run(cfg, *, cancelled):
            entered.set()
            if not self.w.worker.cancelled.wait(5) or not cancelled():
                raise AssertionError('Stop was not delivered to the tracer')
            raise TraceCancelled()

        self.enterContext(patch('engine.simulate', side_effect=run))
        self.w.run_button.click()
        self.assertTrue(entered.wait(5))
        self.assertTrue(self.w.run_button.isEnabled())
        self.assertTrue(self.w.stop_action.isEnabled())
        self.assertFalse(self.w.export.isEnabled())

    def test_escape_keeps_previous_result_and_restores_controls(self):
        w = self.w
        w.assign(dict(backend='cpu', mode='free', rays=2048))
        w.start()
        self.finish()
        previous = w.result
        self.assertIsNotNone(previous)
        self.begin_trace()
        QTest.keyClick(w, Qt.Key_Escape)
        self.assertTrue(w.worker.cancelled.is_set())
        self.assertFalse(w.run_button.isEnabled())
        self.finish()
        self.assertIs(w.result, previous)
        self.assertTrue(w.export.isEnabled())
        self.assertTrue(w.run_button.isEnabled())
        self.assertFalse(w.stop_action.isEnabled())
        self.assertIn('已停止', w.badge.text())

    def test_stop_button_is_not_a_close_request(self):
        self.begin_trace()
        self.w.run_button.click()
        self.finish()
        self.assertTrue(self.w.isVisible())
        self.assertIsNone(self.w.result)
        self.assertFalse(self.w.export.isEnabled())

    def test_close_waits_for_stop_then_respects_unsaved_edits(self):
        w = self.w
        w.fields['rays'].setValue(2048)
        self.begin_trace()
        with patch.object(W.QMessageBox, 'question', return_value=W.QMessageBox.Cancel) as prompt:
            self.assertFalse(w.close())
            prompt.assert_not_called()
            self.finish()
            prompt.assert_called_once()
        self.assertTrue(w.isVisible())
        self.assertTrue(w.dirty)
        self.assertFalse(w.close_pending)
        self.begin_trace()
        with patch.object(W.QMessageBox, 'question', return_value=W.QMessageBox.Discard):
            self.assertFalse(w.close())
            self.finish()
        self.assertFalse(w.isVisible())
