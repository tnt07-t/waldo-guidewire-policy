"""Synthetic-only loader checks: no real records or images are needed."""

from concurrent.futures import ThreadPoolExecutor
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from guidewire.data.dataset import GuidewireDataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Distinct pixel values reveal wrong case selection or frame ordering.
        records = []
        for row in range(3):
            paths = []
            for frame in range(7):
                path = "row{}-image{}.png".format(row, frame)
                Image.new("L", (13, 11), row * 10 + frame).save(self.root / path)
                paths.append(path)
            # Clean images are brighter than marked ones so the two cannot be confused.
            clean_paths = []
            for frame in range(7):
                path = "row{}-clean{}.png".format(row, frame)
                Image.new("L", (13, 11), 100 + row * 10 + frame).save(self.root / path)
                clean_paths.append(path)
            records.append({
                "case_id": "invented-case-{}".format(row),
                "episode": "invented-episode-{}".format(row),
                "paths": paths,
                "clean_paths": clean_paths,
                "goal_xy": [6.25 + row, 4.75],
                "depth_relative_mm": [row, -4, -3, -2, -1, 0],
                "history_offsets_s": [-9, -7, -4, -2, -1, 0],
                "label": row % 2,
            })
        (self.root / "cases.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        # Nonsequential rows and fold numbers catch split-index confusion.
        (self.root / "splits.json").write_text(json.dumps([
            {"fold": 42, "train": [2, 0], "validation": [1], "test": []},
            {"fold": 99, "train": [1], "validation": [], "test": [0, 2]},
        ]), encoding="utf-8")

    def dataset(self, **kwargs):
        return GuidewireDataset(self.root, split_position=kwargs.get("split_position", 0),
                                partition=kwargs.get("partition", "train"))

    def test_selection_alignment_and_original_pixels(self):
        dataset = self.dataset()
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.fold, 42)
        case = dataset[0]
        self.assertEqual(case["row_index"], 2)
        self.assertEqual(case["case_id"], "invented-case-2")
        self.assertEqual(case["episode"], "invented-episode-2")
        self.assertEqual(case["label"], 0)
        images = [case["goal"]] + case["history"]
        self.assertEqual([im.getpixel((0, 0)) for im in images], list(range(20, 27)))
        self.assertTrue(all(im.size == (13, 11) and im.mode == "L" for im in images))
        self.assertEqual(case["depth_relative_mm"], [2, -4, -3, -2, -1, 0])
        self.assertEqual(case["history_offsets_s"], [-9, -7, -4, -2, -1, 0])
        # The loaded images remain usable after their source files are removed.
        for path in self.root.glob("row2-*.png"):
            path.unlink()
        self.assertEqual(case["goal"].getpixel((0, 0)), 20)

    def test_other_split_and_partition(self):
        dataset = self.dataset(split_position=1, partition="test")
        self.assertEqual([dataset[i]["row_index"] for i in range(len(dataset))], [0, 2])
        self.assertEqual(len(self.dataset(partition="test")), 0)

    def test_goal_and_latest_read_only_the_two_selected_images(self):
        dataset = self.dataset()
        record = dataset.records[dataset.indices[0]]
        for path in record["paths"][1:-1] + record["clean_paths"]:
            (self.root / path).unlink()

        goal, latest, xy = dataset.read_goal_and_latest(0)
        self.assertEqual(goal.getpixel((0, 0)), 20)
        self.assertEqual(latest.getpixel((0, 0)), 26)
        self.assertEqual(xy, (8.25, 4.75))

    def test_latest_only_decodes_f6(self):
        dataset = self.dataset()
        record = dataset.records[dataset.indices[0]]
        for path in record["paths"][:-1] + record["clean_paths"]:
            (self.root / path).unlink()
        del record["depth_relative_mm"], record["history_offsets_s"]

        latest, goal = dataset.read_latest(0)
        self.assertEqual(latest.getpixel((0, 0)), 26)
        self.assertEqual(goal, (8.25, 4.75))

    def test_color_images_are_not_converted(self):
        Image.new("RGBA", (17, 19), (11, 22, 33, 44)).save(
            self.root / "row2-image0.png")
        image = self.dataset()[0]["goal"]
        self.assertEqual(image.mode, "RGBA")
        self.assertEqual(image.size, (17, 19))
        self.assertEqual(image.getpixel((0, 0)), (11, 22, 33, 44))

    def test_missing_or_corrupt_image_fails_instead_of_skipping(self):
        path = self.root / "row2-image3.png"
        path.unlink()
        with self.assertRaisesRegex(OSError, "record row 2"):
            self.dataset()[0]
        path.write_bytes(b"not an image")
        with self.assertRaisesRegex(OSError, "record row 2"):
            self.dataset()[0]

    def test_unsafe_paths_are_rejected(self):
        dataset = self.dataset()
        for path in ("../outside.png", "/outside.png"):
            dataset.records[2]["paths"][0] = path
            with self.assertRaises(ValueError):
                dataset[0]

    def test_unmarked_goal_and_goal_xy(self):
        dataset = self.dataset()
        case = dataset[0]
        self.assertEqual(case["goal_raw"].getpixel((0, 0)), 120)
        self.assertEqual(case["goal_raw"].size, (13, 11))
        self.assertEqual(case["goal_raw"].mode, "L")
        self.assertEqual(case["goal"].getpixel((0, 0)), 20)
        self.assertEqual(case["goal_xy"], [8.25, 4.75])
        # The returned list is a copy, so edits do not reach the loaded record.
        case["goal_xy"][0] = 999
        self.assertEqual(dataset.records[2]["goal_xy"], [8.25, 4.75])

    def test_unsafe_unmarked_goal_path_is_rejected(self):
        dataset = self.dataset()
        for path in ("../outside.png", "/outside.png"):
            dataset.records[2]["clean_paths"][0] = path
            with self.assertRaises(ValueError):
                dataset[0]

    def test_wrong_clean_paths_or_goal_xy_length_fails(self):
        dataset = self.dataset()
        dataset.records[2]["clean_paths"].pop()
        with self.assertRaisesRegex(ValueError, "clean paths"):
            dataset[0]
        dataset = self.dataset()
        dataset.records[2]["goal_xy"].append(1.0)
        with self.assertRaisesRegex(ValueError, "goal_xy"):
            dataset[0]

    def test_batched_windows_decode_shared_frames_once(self):
        dataset = self.dataset()
        # Overlapping windows of one episode share their newest history frame here.
        dataset.records[0]["paths"][-1] = dataset.records[2]["paths"][-1]
        expected = [dataset.read_window(i, 4) for i in range(2)]
        with mock.patch.object(dataset, "_read_image", wraps=dataset._read_image) as read:
            cases = dataset.read_windows(range(2), 4, workers=4)
        # Goal, unmarked goal and four history frames per case, one shared.
        self.assertEqual(read.call_count, 11)
        self.assertIs(cases[0]["history"][-1], cases[1]["history"][-1])
        with ThreadPoolExecutor(3) as pool:
            pooled = dataset.read_window(1, 4, pool=pool)
        for case, target in zip([*cases, pooled], [*expected, expected[1]]):
            images = [case["goal"], case["goal_raw"], *case["history"]]
            wanted = [target["goal"], target["goal_raw"], *target["history"]]
            self.assertEqual([(im.mode, im.size, im.tobytes()) for im in images],
                             [(im.mode, im.size, im.tobytes()) for im in wanted])
            self.assertEqual({k: v for k, v in case.items() if k not in ("goal", "goal_raw", "history")},
                             {k: v for k, v in target.items() if k not in ("goal", "goal_raw", "history")})
        unmarked = dataset.read_windows([0], 3, marked_goal=False, workers=2)[0]
        self.assertIsNone(unmarked["goal"])
        self.assertEqual(len(unmarked["history"]), 3)

    def test_batched_windows_report_a_bad_frame(self):
        (self.root / "row0-image4.png").write_bytes(b"not an image")
        with self.assertRaisesRegex(OSError, "record row 0"):
            self.dataset().read_windows(range(2), 6, workers=3)

    def test_invalid_selection_fails(self):
        for position in (-1, 2, True):
            with self.assertRaises(ValueError):
                self.dataset(split_position=position)
        with self.assertRaises(ValueError):
            self.dataset(partition="typo")
        with self.assertRaises(IndexError):
            self.dataset()[2]


if __name__ == "__main__":
    unittest.main()
