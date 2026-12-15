import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from guidewire.pipeline.p1 import SCHEMAS
from guidewire.pipeline.train_p1 import (
    allocation_report, load_case_cache, parse_slurm_time, report_status, save_case_cache,
)


class TrainP1StatusTests(unittest.TestCase):
    def test_slurm_time_and_finish_estimate(self):
        self.assertEqual(parse_slurm_time("19:30"), 19 * 60 + 30)
        self.assertEqual(parse_slurm_time("1:02:03"), 3723)
        self.assertEqual(parse_slurm_time("1-00:00:05"), 86405)
        self.assertIsNone(parse_slurm_time("UNLIMITED"))
        self.assertTrue(allocation_report(10, 100, 200))
        self.assertFalse(allocation_report(10, 180, 200))
        self.assertIsNone(allocation_report(10, None, 200))

    def test_case_cache_round_trip_and_status_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = {name: np.arange(len(names), dtype=np.float32) for name, names in SCHEMAS.items()}
            path = root / "case.npz"
            save_case_cache(path, "invented", 1, rows)
            loaded, label = load_case_cache(path, "invented")
            self.assertEqual(label, 1)
            np.testing.assert_array_equal(loaded["baseline"], rows["baseline"])
            (root / "status.json").write_text(json.dumps({"state": "extracting_train"}))
            report = report_status(root)
            self.assertFalse(report["summary_complete"])
            self.assertEqual(report["saved_fits"], 0)
            self.assertEqual(report["status"]["state"], "extracting_train")


if __name__ == "__main__":
    unittest.main()
