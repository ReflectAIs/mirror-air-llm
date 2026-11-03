"""Unit tests for the benchmark harness infrastructure (JSONL persistence, resume).

These tests exercise the JsonlStore and resume logic WITHOUT loading any model,
so they run instantly and don't touch the GPU.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_scalability import JsonlStore, RunMetrics  # noqa: E402


class TestJsonlStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "runs.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def _make_metrics(self, model, config, length, iteration, status="ok"):
        return RunMetrics(
            model=model, config=config, length=length, iteration=iteration, status=status
        )

    def test_append_and_reload(self):
        store = JsonlStore(self.path)
        store.append(self._make_metrics("M", "A", 16, 0).to_dict())
        store.append(self._make_metrics("M", "B", 16, 0).to_dict())
        recs = store.load_all()
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["config"], "A")

    def test_resume_skips_completed(self):
        # First run completes config A.
        store = JsonlStore(self.path)
        store.append(self._make_metrics("M", "A", 16, 0).to_dict())
        self.assertTrue(store.is_completed("M", "A", 16, 0))
        self.assertFalse(store.is_completed("M", "B", 16, 0))

        # New store instance (simulating a resumed process) sees A as completed.
        store2 = JsonlStore(self.path)
        self.assertTrue(store2.is_completed("M", "A", 16, 0))
        self.assertFalse(store2.is_completed("M", "B", 16, 0))

    def test_corrupt_line_ignored(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write('{"model": "M", "config": "A", "length": 16, "iteration": 0}\n')
            f.write("not-json\n")
            f.write('{"model": "M", "config": "B", "length": 16, "iteration": 0}\n')
        store = JsonlStore(self.path)
        recs = store.load_all()
        self.assertEqual(len(recs), 2)
        self.assertTrue(store.is_completed("M", "A", 16, 0))
        self.assertTrue(store.is_completed("M", "B", 16, 0))

    def test_failed_run_recorded(self):
        store = JsonlStore(self.path)
        m = self._make_metrics("M", "C", 64, 1, status="failed")
        m.error = "boom"
        store.append(m.to_dict())
        recs = store.load_all()
        self.assertEqual(recs[0]["status"], "failed")
        self.assertEqual(recs[0]["error"], "boom")


if __name__ == "__main__":
    unittest.main()