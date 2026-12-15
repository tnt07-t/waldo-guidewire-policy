"""Invented-dataset check of the preparation timing script; no real data."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from guidewire.diagnostics.preparation_speed import main


class PreparationSpeedTests(unittest.TestCase):
    def test_reports_equal_outputs_for_both_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            rows = []
            for index in range(5):
                name = "{}.png".format(index)
                image = Image.new("RGB", (120, 120), (200 - index * 4,) * 3)
                # A dark wire, further right in every case.
                ImageDraw.Draw(image).rectangle((30 + 12 * index, 30, 32 + 12 * index, 90), fill=(25, 25, 25))
                image.save(data / name)
                rows.append({"paths": [name] * 7, "clean_paths": [name] * 7, "goal_xy": [60, 60],
                             "depth_relative_mm": [-5, -4, -3, -2, -1, 0],
                             "history_offsets_s": [-5, -4, -3, -2, -1, 0], "label": index % 2,
                             "case_id": "invented-{}".format(index), "episode": "invented-{}".format(index)})
            (data / "cases.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            (data / "splits.json").write_text(json.dumps(
                [{"fold": 0, "train": [0, 1, 2], "validation": [3], "test": [4]}]))
            for model_history in ("latest", "all"):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    main(["--data-dir", str(data), "--split-position", "0", "--cases", "8", "--batch-size", "2",
                          "--device", "cpu", "--model-history", model_history, "--wire-localization",
                          "--contrast-vessel-enhancement"])
                report = output.getvalue()
                with self.subTest(model_history=model_history):
                    self.assertIn("3 training cases, cpu", report)
                    self.assertIn("wire crop + contrast_vessel_enhancement", report)
                    self.assertIn("equal crop boxes: 3/3", report)
                    self.assertIn("model tensors: identical", report)
                    self.assertNotIn("invented", report)


if __name__ == "__main__":
    unittest.main()
