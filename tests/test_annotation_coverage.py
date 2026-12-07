import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from guidewire.diagnostics import annotation_coverage


class AnnotationCoverageTests(unittest.TestCase):
    def test_shift_changes_coverage_near_frame_edges(self):
        for goal, tip in (((100, 100), (450, 450)), ((950, 950), (600, 600))):
            with self.subTest(goal=goal):
                self.assertFalse(annotation_coverage.tip_in_goal_crop(
                    goal, tip, (1065, 1050), 512, 32, keep_in_frame=False))
                self.assertTrue(annotation_coverage.tip_in_goal_crop(
                    goal, tip, (1065, 1050), 512, 32, keep_in_frame=True))

    def test_goal_is_rounded_and_margin_is_inclusive(self):
        self.assertTrue(annotation_coverage.tip_in_goal_crop(
            (500.5, 500.5), (277, 725), (1065, 1050), 512, 32, keep_in_frame=False))
        self.assertFalse(annotation_coverage.tip_in_goal_crop(
            (500.5, 500.5), (276.99, 725), (1065, 1050), 512, 32, keep_in_frame=False))

    def test_zero_margin_excludes_first_pixel_beyond_crop(self):
        self.assertTrue(annotation_coverage.tip_in_goal_crop(
            (500, 500), (755, 755), (1065, 1050), 512, 0, keep_in_frame=False))
        self.assertFalse(annotation_coverage.tip_in_goal_crop(
            (500, 500), (756, 755), (1065, 1050), 512, 0, keep_in_frame=False))

    def test_report_excludes_empty_marks_and_other_role(self):
        record = {"goal_xy": [100, 100], "image_size_wh": [1065, 1050], "label": 0}
        dataset = SimpleNamespace(records=[dict(record, episode=f"episode-{i}") for i in range(3)],
                                  indices=[2, 0, 1])
        with tempfile.TemporaryDirectory() as directory:
            marks = Path(directory) / "marks.csv"
            marks.write_text("position,role,points\n0,tune,450 450\n1,tune,\n2,holdout,100 100\n")
            output = io.StringIO()
            with patch.object(annotation_coverage, "GuidewireDataset", return_value=dataset), \
                 patch.object(annotation_coverage, "choose_marking",
                              return_value={0: "tune", 1: "tune", 2: "holdout"}), \
                 contextlib.redirect_stdout(output):
                annotation_coverage.main(["--data-dir", directory, "--marks-csv", str(marks),
                                          "--crop-sizes", "512"])
        result = output.getvalue()
        self.assertIn("tune: 2/2 marked, 1 visible, 1 marked no visible wire", result)
        self.assertIn("centered\t512\tall\t0\t1\t0.0%", result)
        self.assertIn("shifted in frame\t512\tRETRACT\t1\t1\t100.0%", result)
        self.assertIn("shifted in frame\t512\tADVANCE\t0\t0\tNA\tNA\tNA", result)
        self.assertNotIn("450", result)
