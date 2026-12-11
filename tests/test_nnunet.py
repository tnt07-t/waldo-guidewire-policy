"""Invented-input unit tests for guidewire.nnunet export and evaluation."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from guidewire.nnunet.evaluate import (
    centerline_overlap,
    connected_components_count,
    dice_iou,
    evaluate_directories,
    goal_hit_and_chance,
)
from guidewire.nnunet.export import (
    make_episode_splits,
    rasterize_polyline,
    read_wire_marks,
    write_dataset_files,
)


class TestNnunetExport(unittest.TestCase):
    def test_rasterize_polyline_draws_band(self):
        mask = rasterize_polyline([(5, 10), (25, 10)], (32, 32), radius=1)
        self.assertEqual(mask.shape, (32, 32))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(mask[10, 15] == 1)
        self.assertTrue(mask[9, 15] == 1)
        self.assertTrue(mask[0, 0] == 0)

    def test_rasterize_empty_returns_zeros(self):
        mask = rasterize_polyline([], (16, 16), radius=2)
        self.assertEqual(int(mask.sum()), 0)

    def test_episode_splits_have_no_leakage(self):
        case_ids = [f"c{i}" for i in range(15)]
        episodes = [f"ep{i // 3}" for i in range(15)]  # 5 episodes, 3 cases each
        splits = make_episode_splits(case_ids, episodes, n_splits=5)
        self.assertEqual(len(splits), 5)
        ep_by_case = dict(zip(case_ids, episodes))
        for fold in splits:
            tr_eps = {ep_by_case[c] for c in fold["train"]}
            va_eps = {ep_by_case[c] for c in fold["val"]}
            self.assertFalse(tr_eps & va_eps)
            self.assertEqual(len(fold["train"]) + len(fold["val"]), 15)

    def test_write_dataset_files_and_read_marks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ds_json, splits = write_dataset_files(
                tmp / "raw",
                tmp / "pre",
                label_name="vessel",
                channel_names=["cleaned_gray"],
                case_ids=["c0", "c1", "c2", "c3"],
                episodes=["e0", "e1", "e2", "e3"],
                n_splits=2,
            )
            self.assertEqual(ds_json["numTraining"], 4)
            self.assertTrue((tmp / "raw" / "dataset.json").is_file())
            self.assertEqual(len(json.loads((tmp / "pre" / "splits_final.json").read_text())), 2)

            csv_path = tmp / "marks.csv"
            csv_path.write_text("position,role,points\n3,tune,10 20;15 25\n7,holdout,\n")
            marks = read_wire_marks(csv_path)
            self.assertEqual(marks[3]["role"], "tune")
            self.assertEqual(marks[3]["points"], [(10.0, 20.0), (15.0, 25.0)])
            self.assertEqual(marks[7]["points"], [])


class TestNnunetEvaluate(unittest.TestCase):
    def test_dice_iou_and_components(self):
        a = np.zeros((32, 32), dtype=np.uint8)
        a[4:10, 4:10] = 1
        b = a.copy()
        d, j = dice_iou(a, b)
        self.assertAlmostEqual(d, 1.0)
        self.assertAlmostEqual(j, 1.0)
        b[20:24, 20:24] = 1
        self.assertEqual(connected_components_count(b), 2)

    def test_centerline_overlap_and_goal_hit(self):
        gt = np.zeros((40, 40), dtype=np.uint8)
        gt[20, 5:35] = 1
        pred = np.zeros((40, 40), dtype=np.uint8)
        pred[21, 5:35] = 1  # shifted by 1 px, within tolerance=3
        cl = centerline_overlap(pred, gt, tolerance=3)
        self.assertGreater(cl["cldice"], 0.9)

        hit, chance = goal_hit_and_chance(gt, (20, 22), radius=5)
        self.assertTrue(hit)
        self.assertGreater(chance, 0.0)

    def test_evaluate_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir, tdir = Path(tmp) / "pred", Path(tmp) / "tgt"
            pdir.mkdir()
            tdir.mkdir()
            arr = np.zeros((32, 32), dtype=np.uint8)
            arr[10:15, 5:25] = 1
            Image.fromarray(arr).save(pdir / "case_1.png")
            Image.fromarray(arr).save(tdir / "case_1.png")
            metrics = evaluate_directories(pdir, tdir)
            self.assertEqual(metrics["n_cases"], 1)
            self.assertAlmostEqual(metrics["dice_mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
